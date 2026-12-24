//! End-to-end and unit invariant verification suite for `pvault-topo-train` (`RM-176` Phase 0B).
#![expect(
    clippy::expect_used,
    reason = "integration tests assert invariants via expect"
)]

use pvault_3d::membrane_slab::{MembraneSlabClass, MembraneSlabResult, MembraneSlabSpan};
use pvault_3d::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms, synthesize_ideal_backbone};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_core::epistasis::FLAT_MSA_GAP_BYTE;
use pvault_core::types::{
    CanonicalSpan0, DeltaOp, EntropyBin, ExperimentalResolution, RawRefSeqSegment, Residue,
    SecondaryStructure, SequenceDelta, State3Di, StructureSource, TaxId, TopologyMode,
};
use pvault_storage::format::IntegrityPolicy;
use pvault_storage::p3d::format::P3dChainInput;
use pvault_storage::p3d::writer::StructureVaultWriter;
use pvault_storage::taxonomy::{TaxPvtaxBuilder, TaxPvtaxView, TaxonomyInputSource};
use pvault_storage::writer::{IngestCluster, IngestMember, VaultWriter};
use pvault_topo_train::crf_labels::{
    CrfMaskBuildSpec, SilverSlabNonTmPolicy, SortingPrefixSpec, Span1Based, build_crf_label_masks,
    verify_label_mask_satisfiable, verify_label_mask_satisfiable_with_min_tm_duration,
};
use pvault_topo_train::features_3d::{
    AfdbV2FeatureInputs, ProjectedChainSlab, compute_in_slab_ss_fractions,
    compute_positive_inside_sign, evaluate_chain_slab, extract_strict_full_length_afdb_features,
    extract_strict_full_length_afdb_features_v2, passes_strict_unannotated_beta_barrel_gate,
};
use pvault_topo_train::features_msa::summarize_flat_msa;
use pvault_topo_train::folds::{
    FoldCandidateKey, PairwiseFoldCandidate, assign_cluster_stratified_folds,
    assign_pairwise_sw_stratified_folds, verify_cross_fold_zero_leakage,
};
use pvault_topo_train::memprotmd::{
    MemProtMdRecord, NagOrientationAnchor, NagOrientationContext, parse_memprotmd_tsv,
    parse_nag_anchors_tsv, select_best_memprotmd_by_accession, synthesize_nag_oriented_topo_doms,
    validate_memprotmd_whole_chain,
};
use pvault_topo_train::quarantine::{QuarantineHitReason, QuarantineIndex};
use pvault_topo_train::quarantine_homolog::LocalHomologScratch;
use pvault_topo_train::shard_io::{
    ExtractedProteinItem, PvtshdShardBuilder, PvtshdShardView, StagedShardSet, TopoTrainManifest,
    verify_staged_shards_zero_leakage,
};
use pvault_topo_train::taxonomy::LineageTax6Resolver;
use pvault_topo_train::types::{
    CanonicalClusterKey, CoarseTaxonomy, CommercialSpdxLicense, EvidenceAdmissionPolicy,
    LabelSourceTier, LineageTax6, MSA_PROFILE_CHANNELS, MsaExtractMode, N_TERM_INTACT_WINDOW_AA,
    PVTSHD_V1_MAGIC, PVTSHD_V2_MAGIC, PVTSHD_V3_MAGIC, PvtshdFormatVersion, RawTopoRecord,
    RawTopoShardHeader, STRUCT_3D_CHANNELS, STRUCT_3D_CHANNELS_V1, STRUCT_3D_CHANNELS_V2,
    STRUCT_3D_CHANNELS_V3, SilverSlabPolicy, SlabSourceKind, TopoProteinClass, col_flags,
    crf_state, presence_flags,
};
use pvault_topo_train::uniprot_tsv::{
    CandidateParseStats, FtEvidenceTier, ParsedIntramemFt, ParsedTopoDomFt, ParsedTransitFt,
    TopoDomSide, TransitKind, TransmemKind, has_twin_arginine_motif,
    is_pure_gold269_soluble_negative, matches_canonical_lipobox, parse_sorting_tm_tsv,
};
use pvault_topo_train::{TopoExtractConfig, TopoExtractPaths, run_topo_extract_pipeline};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn make_seq(pattern: &str, total_len: usize) -> Vec<Residue> {
    let base: Vec<Residue> = pattern.bytes().filter_map(Residue::from_ascii).collect();
    (0..total_len).map(|i| base[i % base.len()]).collect()
}

fn seq_to_string(seq: &[Residue]) -> String {
    seq.iter().map(|r| r.to_char()).collect()
}

#[test]
fn test_crf_13state_disjoint_graph_bipartite_adjacent_intramem_and_anti_sp_poisoning() {
    // 1. Disjointness: AlphaTm <-> BetaOmp cross-subgraph transitions must be impossible.
    assert!(!verify_label_mask_satisfiable(&[
        crf_state::INSIDE,
        crf_state::ALPHA_TM_IN_TO_OUT,
        crf_state::OUTSIDE,
        crf_state::BETA_OMP_OUT_TO_IN,
        crf_state::OMP_PERIPLASM,
    ]));
    assert!(!verify_label_mask_satisfiable(&[
        crf_state::MTP,
        crf_state::BETA_OMP_IN_TO_OUT,
        crf_state::OMP_OUTSIDE,
    ]));
    assert!(!verify_label_mask_satisfiable(&[
        crf_state::CTP,
        crf_state::OMP_PERIPLASM,
    ]));
    assert!(!verify_label_mask_satisfiable(&[
        crf_state::SEC_SPII,
        crf_state::OMP_PERIPLASM,
    ]));
    assert!(!verify_label_mask_satisfiable(&[
        crf_state::TAT,
        crf_state::OMP_PERIPLASM,
    ]));

    // 2. Bipartite Mtp/Ctp -> Outside -> AlphaTmOutToIn -> Inside must be satisfiable.
    assert!(verify_label_mask_satisfiable(&[
        crf_state::MTP,
        crf_state::MTP,
        crf_state::OUTSIDE,
        crf_state::ALPHA_TM_OUT_TO_IN,
        crf_state::INSIDE,
    ]));
    assert!(verify_label_mask_satisfiable(&[
        crf_state::CTP,
        crf_state::OUTSIDE,
        crf_state::ALPHA_TM_OUT_TO_IN,
        crf_state::INSIDE,
    ]));

    // 3. Immediate Sorting -> TM transitions (`TM1.start == cleavage_pos + 1`).
    let imm_res = build_crf_label_masks(&CrfMaskBuildSpec {
        seq_len: 80,
        primary_class: TopoProteinClass::AlphaTm,
        coarse_tax: CoarseTaxonomy::Euk,
        verified_sorting: Some(SortingPrefixSpec {
            state_bit: crf_state::SEC_SPI,
            exact_end_1based: Some(20),
        }),
        has_rule_only_sorting: false,
        tm_spans: &[Span1Based {
            start_1based: 21,
            end_1based: 41,
        }],
        topo_doms: &[ParsedTopoDomFt {
            start_1based: 42,
            end_1based: 80,
            side: TopoDomSide::Inside,
            evidence: FtEvidenceTier::Gold269,
        }],
        intramems: &[],
        slab_observed: None,
        silver_slab_non_tm_policy: SilverSlabNonTmPolicy::StrictLoop,
        protected_loop_positions_1based: &[],
        min_tm_duration_aa: 1,
    })
    .expect("immediate SecSpi->AlphaTmOutToIn must be satisfiable");
    assert!(verify_label_mask_satisfiable(&imm_res.label_masks));
    assert_eq!(imm_res.label_masks[19], crf_state::SEC_SPI);
}

#[test]
fn test_crf_adjacent_tm_junctions_and_intramem_masks() {
    // 4. 0-gap adjacent TRANSMEM junctions (`end_k + 1 == start_{k+1}`) + INTRAMEM.
    let adj_res = build_crf_label_masks(&CrfMaskBuildSpec {
        seq_len: 120,
        primary_class: TopoProteinClass::AlphaTm,
        coarse_tax: CoarseTaxonomy::Euk,
        verified_sorting: None,
        has_rule_only_sorting: false,
        tm_spans: &[
            Span1Based {
                start_1based: 15,
                end_1based: 35,
            },
            Span1Based {
                start_1based: 36,
                end_1based: 56,
            },
        ],
        topo_doms: &[
            ParsedTopoDomFt {
                start_1based: 1,
                end_1based: 14,
                side: TopoDomSide::Inside,
                evidence: FtEvidenceTier::Curated305,
            },
            ParsedTopoDomFt {
                start_1based: 57,
                end_1based: 120,
                side: TopoDomSide::Inside,
                evidence: FtEvidenceTier::Curated305,
            },
        ],
        intramems: &[ParsedIntramemFt {
            start_1based: 70,
            end_1based: 85,
            evidence: FtEvidenceTier::Curated305,
        }],
        slab_observed: None,
        silver_slab_non_tm_policy: SilverSlabNonTmPolicy::StrictLoop,
        protected_loop_positions_1based: &[],
        min_tm_duration_aa: 1,
    })
    .expect("adjacent TM + same-side INTRAMEM must be satisfiable");
    assert_eq!(adj_res.adjacent_tm_junctions_relaxed, 1);
    assert!(verify_label_mask_satisfiable(&adj_res.label_masks));
    // Same-side flanked INTRAMEM takes Inside loop state.
    assert_eq!(adj_res.label_masks[75], crf_state::INSIDE);
}

#[test]
fn test_crf_anti_sp_poisoning_and_silver_slab_unobserved_masks() {
    // 5. Anti-SP-Poisoning on rule-only-SP BetaOMP: N-term prefix unions SecSpi (never Mtp/Ctp).
    let beta_res = build_crf_label_masks(&CrfMaskBuildSpec {
        seq_len: 100,
        primary_class: TopoProteinClass::BetaOmp,
        coarse_tax: CoarseTaxonomy::Bac,
        verified_sorting: None,
        has_rule_only_sorting: true,
        tm_spans: &[
            Span1Based {
                start_1based: 30,
                end_1based: 40,
            },
            Span1Based {
                start_1based: 50,
                end_1based: 60,
            },
        ],
        topo_doms: &[],
        intramems: &[],
        slab_observed: None,
        silver_slab_non_tm_policy: SilverSlabNonTmPolicy::StrictLoop,
        protected_loop_positions_1based: &[],
        min_tm_duration_aa: 1,
    })
    .expect("rule-only-SP BetaOMP must be satisfiable");
    assert!(beta_res.n_term_sorting_marginalized);
    assert_ne!(beta_res.label_masks[0] & crf_state::SEC_SPI, 0);
    assert_eq!(beta_res.label_masks[0] & crf_state::MTP, 0);
    assert_eq!(beta_res.label_masks[30] & crf_state::SEC_SPI, 0);

    // 6. SilverSlab3d sp_cleavage_end0 / unmodeled prefix:
    // Full-length AFDB (unobserved from residue 0) gets Loop | AlphaTm* | compatible Sorting;
    // internal unobserved span (not starting at residue 0) gets Loop | AlphaTm* WITHOUT Sorting.
    let mut obs_afdb = vec![true; 100];
    for slot in &mut obs_afdb[0..25] {
        *slot = false;
    }
    let afdb_slab_res = build_crf_label_masks(&CrfMaskBuildSpec {
        seq_len: 100,
        primary_class: TopoProteinClass::AlphaTm,
        coarse_tax: CoarseTaxonomy::Euk,
        verified_sorting: None,
        has_rule_only_sorting: false,
        tm_spans: &[Span1Based {
            start_1based: 40,
            end_1based: 60,
        }],
        topo_doms: &[],
        intramems: &[],
        slab_observed: Some(&obs_afdb),
        silver_slab_non_tm_policy: SilverSlabNonTmPolicy::StrictLoop,
        protected_loop_positions_1based: &[],
        min_tm_duration_aa: 1,
    })
    .expect("AFDB slab unobserved N-term");
    assert!(afdb_slab_res.n_term_sorting_marginalized);
    assert_ne!(
        afdb_slab_res.label_masks[5] & crf_state::ALPHA_TM_IN_TO_OUT,
        0
    );
    assert_ne!(afdb_slab_res.label_masks[5] & crf_state::SEC_SPI, 0);
    assert_ne!(afdb_slab_res.label_masks[5] & crf_state::MTP, 0);

    let mut obs_internal = vec![true; 100];
    for slot in &mut obs_internal[10..25] {
        *slot = false;
    }
    let int_slab_res = build_crf_label_masks(&CrfMaskBuildSpec {
        seq_len: 100,
        primary_class: TopoProteinClass::AlphaTm,
        coarse_tax: CoarseTaxonomy::Euk,
        verified_sorting: None,
        has_rule_only_sorting: false,
        tm_spans: &[Span1Based {
            start_1based: 40,
            end_1based: 60,
        }],
        topo_doms: &[],
        intramems: &[],
        slab_observed: Some(&obs_internal),
        silver_slab_non_tm_policy: SilverSlabNonTmPolicy::StrictLoop,
        protected_loop_positions_1based: &[],
        min_tm_duration_aa: 1,
    })
    .expect("internal unobserved span");
    assert!(!int_slab_res.n_term_sorting_marginalized);
    assert_ne!(
        int_slab_res.label_masks[15] & crf_state::ALPHA_TM_IN_TO_OUT,
        0
    );
    assert_eq!(int_slab_res.label_masks[15] & crf_state::SEC_SPI, 0);
}

#[test]
fn test_lipobox_tat_soluble_purity_and_isoform_guard() {
    // Lipobox: [LVI][ASTVI][GAS]|C at cleavage_pos_1based = 15 (0-based C at idx 15).
    let lipo_seq: Vec<Residue> = "MKKLLLLLLLLLLAGCDEKRSQ"
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    assert!(matches_canonical_lipobox(&lipo_seq, 15));
    let non_lipo_seq: Vec<Residue> = "MKKLLLLLLLLLLPKADEKRSQ"
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    assert!(!matches_canonical_lipobox(&non_lipo_seq, 15));

    let tat_seq: Vec<Residue> = "MSRRQFLKGLGAAALAAQPA"
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    assert!(has_twin_arginine_motif(&tat_seq, Some(18)));

    // Soluble purity guard rejects dual-localized membrane/secreted/organellar annotations.
    assert!(is_pure_gold269_soluble_negative(
        "SUBCELLULAR LOCATION: Cytoplasm {ECO:0000269|PubMed:12345}.",
        "Cytoplasm;Hydrolase;3D-structure"
    ));
    assert!(!is_pure_gold269_soluble_negative(
        "SUBCELLULAR LOCATION: Cytoplasm {ECO:0000269|PubMed:12345}. Cell membrane {ECO:0000269|PubMed:12345}.",
        "Cytoplasm;Cell membrane"
    ));
    assert!(!is_pure_gold269_soluble_negative(
        "SUBCELLULAR LOCATION: Cytoplasm {ECO:0000305}.",
        "Cytoplasm"
    ));

    // Canonical isoform-1 feature guard ignores `<ACC>-2:` spans.
    let dir = tempfile::tempdir().expect("tempdir");
    let tsv = dir.path().join("iso.tsv");
    fs::write(
        &tsv,
        "Entry\tEntry Name\tOrganism (ID)\tSignal peptide\tTransit peptide\tTransmembrane\tTopological domain\tIntramembrane\tLipidation\tSubcellular location [CC]\tKeywords\tPDB\tLength\n\
         P15309\tPPAP_HUMAN\t9606\tSIGNAL 1..20; /evidence=\"ECO:0000269\"\t\tTRANSMEM P15309-2:40..60; /note=\"Helical\"; /evidence=\"ECO:0000269\"\t\t\t\t\tSecreted\t\t100\n",
    )
    .expect("write tsv");
    let mut stats = CandidateParseStats::default();
    let rows = parse_sorting_tm_tsv(&tsv, &mut stats).expect("parse");
    assert_eq!(rows.len(), 1);
    assert!(rows[0].transmems.is_empty());
    assert_eq!(stats.isoform_scoped_features_ignored, 1);
}

#[test]
fn test_three_line_fasta_with_gt_transit_label_line_parsing() {
    let dir = tempfile::tempdir().expect("tempdir");
    let fasta = dir.path().join("alpha.3line.fasta");
    fs::write(
        &fasta,
        ">A0A1D8PJX3|M+T|5\n\
         MSSLAFRTLRNGLGLKSSVR\n\
         >UUUUUUUGGGGMMMMgggg\n\
         >P12345|M|1\n\
         MKKLLLLLLLLLLLLAAQPA\n\
         IIIIIIMMMMMMMMMOOOOO\n",
    )
    .expect("write 3line fasta");
    let q = QuarantineIndex::from_files(&[] as &[PathBuf], &[fasta]).expect("parse quarantine");
    assert_eq!(q.files[0].records_parsed, 2);
    assert!(q.acc_stems.contains("A0A1D8PJX3"));
    assert!(q.acc_stems.contains("P12345"));
    assert!(!q.acc_stems.contains("UUUUUUUGGGGMMMMGGGG"));
}

#[test]
fn test_msa_intact_n_term_all_gap_zeroing_and_permutation_invariance() {
    let l = N_TERM_INTACT_WINDOW_AA + 10; // 80 cols
    let anchor = vec![0u8; l]; // all Alanine

    // Case 1: Anchor + 1 all-gap intact-N-term homolog -> MUST be dropped before Ekeberg,
    // leaving |E(c)| == 1 -> has_msa_col == false, all 22 channels == 0.0!
    let mut msa_all_gap = Vec::with_capacity(2 * l);
    msa_all_gap.extend_from_slice(&anchor);
    msa_all_gap.extend(std::iter::repeat_n(FLAT_MSA_GAP_BYTE, l));
    let prof_gap = summarize_flat_msa(&msa_all_gap, &[true, true], 2, l);
    assert_eq!(prof_gap.msa_depth, 1);
    assert!((prof_gap.n_eff - 1.0).abs() < 1e-6);
    assert!(prof_gap.has_msa_col.iter().all(|&v| !v));
    assert!(prof_gap.profile_f32.iter().all(|&v| v == 0.0));

    // Case 2: Anchor + 1 N-truncated homolog (intact_n_term = false) ->
    // cols 0..70 have |E(c)| == 1 (has_msa_col = false, exact 0.0), cols 70..80 have |E(c)| == 2!
    let mut trunc_row = vec![FLAT_MSA_GAP_BYTE; l];
    for slot in &mut trunc_row[N_TERM_INTACT_WINDOW_AA..l] {
        *slot = 1; // Cys
    }
    let mut msa_trunc = Vec::with_capacity(2 * l);
    msa_trunc.extend_from_slice(&anchor);
    msa_trunc.extend_from_slice(&trunc_row);
    let prof_trunc = summarize_flat_msa(&msa_trunc, &[true, false], 2, l);
    for c in 0..N_TERM_INTACT_WINDOW_AA {
        assert!(!prof_trunc.has_msa_col[c]);
        let base = c * MSA_PROFILE_CHANNELS;
        assert!(
            prof_trunc.profile_f32[base..base + MSA_PROFILE_CHANNELS]
                .iter()
                .all(|&v| v == 0.0)
        );
    }
    for c in N_TERM_INTACT_WINDOW_AA..l {
        assert!(prof_trunc.has_msa_col[c]);
        let base = c * MSA_PROFILE_CHANNELS;
        assert!((prof_trunc.profile_f32[base] - 0.5).abs() < 1e-5);
        assert!((prof_trunc.profile_f32[base + 1] - 0.5).abs() < 1e-5);
        assert!(prof_trunc.profile_f32[base + 20].abs() < 1e-6);
        assert!(prof_trunc.profile_f32[base + 21] > 0.0);
    }

    // Bit-exact train-vs-serve MSA parity with `pvault_query::service::pvtopo::summarize_pvtopo_flat_msa`
    // across columns 0..80 (specifically guarding 40..70 against N-terminal window drift).
    let serve_trunc =
        pvault_query::service::pvtopo::summarize_pvtopo_flat_msa(&msa_trunc, &[true, false], 2, l);
    assert_eq!(prof_trunc.has_msa_col, serve_trunc.has_msa_col);
    assert_eq!(prof_trunc.msa_depth, serve_trunc.msa_depth);
    assert_eq!(prof_trunc.n_eff.to_bits(), serve_trunc.n_eff.to_bits());
    assert_eq!(prof_trunc.profile_f32.len(), serve_trunc.profile_f32.len());
    for (a, b) in prof_trunc
        .profile_f32
        .iter()
        .zip(serve_trunc.profile_f32.iter())
    {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    // Case 3: Permutation invariance across homolog row ordering.
    let mut row_b = vec![2u8; l];
    row_b[0] = FLAT_MSA_GAP_BYTE;
    let mut row_c = vec![3u8; l];
    row_c[0] = 3;
    let mut msa_ab = Vec::new();
    msa_ab.extend_from_slice(&anchor);
    msa_ab.extend_from_slice(&row_b);
    msa_ab.extend_from_slice(&row_c);
    let mut msa_ba = Vec::new();
    msa_ba.extend_from_slice(&anchor);
    msa_ba.extend_from_slice(&row_c);
    msa_ba.extend_from_slice(&row_b);
    let p_ab = summarize_flat_msa(&msa_ab, &[true, true, true], 3, l);
    let p_ba = summarize_flat_msa(&msa_ba, &[true, true, true], 3, l);
    for (a, b) in p_ab.profile_f32.iter().zip(p_ba.profile_f32.iter()) {
        assert!((a - b).abs() < 1e-6, "permutation drift {a} vs {b}");
    }
}

#[test]
fn test_cluster_stratified_cv_determinism_and_no_cluster_splits() {
    let mut items = Vec::new();
    for cid in 0..25u32 {
        let cls = match cid {
            0..=4 => TopoProteinClass::Tat,
            5..=9 => TopoProteinClass::BetaOmp,
            10..=14 => TopoProteinClass::SecSpi,
            _ => TopoProteinClass::Globular,
        };
        let tier = if cid % 2 == 0 {
            LabelSourceTier::Gold269
        } else {
            LabelSourceTier::SilverNonRule
        };
        for m in 0..3u64 {
            items.push(FoldCandidateKey {
                cluster_key: CanonicalClusterKey::UniRef30(cid),
                u30_cid: Some(cid),
                sprot_cid: Some(cid + 10_000),
                seq_hash64: u64::from(cid) * 10 + m,
                primary_class: cls,
                label_tier: tier,
                has_topology_crf_label: true,
                loc10_mask: 0,
            });
        }
    }
    // Add transitive cross-key duplicates: identical seq_hash64 with different cluster_key (Sprot2503 vs UniRef30)
    // and shared sprot_cid across two distinct UniRef30 clusters.
    items.push(FoldCandidateKey {
        cluster_key: CanonicalClusterKey::Sprot2503(99_001),
        u30_cid: None,
        sprot_cid: Some(99_001),
        seq_hash64: 0, // identical sequence to cid=0 member 0
        primary_class: TopoProteinClass::Tat,
        label_tier: LabelSourceTier::Gold269,
        has_topology_crf_label: true,
        loc10_mask: 0,
    });
    items.push(FoldCandidateKey {
        cluster_key: CanonicalClusterKey::UniRef30(500),
        u30_cid: Some(500),
        sprot_cid: Some(10_001), // shares sprot_cid with cid=1
        seq_hash64: 999_999,
        primary_class: TopoProteinClass::AlphaTm,
        label_tier: LabelSourceTier::SilverNonRule,
        has_topology_crf_label: true,
        loc10_mask: 0,
    });
    let folds_fwd = assign_cluster_stratified_folds(&items);
    let mut rev_items = items.clone();
    rev_items.reverse();
    let mut folds_rev = assign_cluster_stratified_folds(&rev_items);
    folds_rev.reverse();
    assert_eq!(
        folds_fwd, folds_rev,
        "CV fold assignment must be permutation-invariant"
    );
    // Verify transitive closure merged both identical seq_hash64 and shared sprot_cid into identical folds.
    let len = items.len();
    assert_eq!(
        folds_fwd[0],
        folds_fwd[len - 2],
        "identical seq_hash64 across UniRef30 and Sprot2503 must share one CV fold"
    );
    assert_eq!(
        folds_fwd[3],
        folds_fwd[len - 1],
        "shared sprot_cid across distinct UniRef30 clusters must share one CV fold"
    );

    let mut cluster_fold: HashMap<CanonicalClusterKey, u8> = HashMap::new();
    let mut tat_folds = HashSet::new();
    for (item, &f) in items.iter().zip(folds_fwd.iter()) {
        assert!(f < 5);
        if let Some(&prev) = cluster_fold.get(&item.cluster_key) {
            assert_eq!(prev, f, "cluster split across folds!");
        } else {
            cluster_fold.insert(item.cluster_key, f);
        }
        if item.primary_class == TopoProteinClass::Tat {
            tat_folds.insert(f);
        }
    }
    assert_eq!(
        tat_folds.len(),
        5,
        "5 rare Tat clusters must span all 5 folds"
    );
}

#[test]
fn test_pvtshd01_roundtrip_corruption_stale_pruning_and_rollback() {
    let dir = tempfile::tempdir().expect("tempdir");
    // Pre-create a stale shard_001.pvtshd to verify two-phase commit prunes it.
    let stale = dir.path().join("shard_001.pvtshd");
    fs::write(&stale, b"stale").expect("write stale");

    let mut staging = StagedShardSet::new(dir.path()).expect("staging");
    let mut builder = PvtshdShardBuilder::new(0);
    let item = ExtractedProteinItem {
        accession: "P00001".to_owned(),
        record: RawTopoRecord {
            seq_hash64: 0x1234_5678,
            cluster_id: 42,
            sprot_cluster_id: 7,
            tax_id: 9606,
            msa_depth: 1,
            n_eff: 1.0,
            slab_orientation_score: 0.0,
            seq_len: 20,
            cleavage_pos: 0,
            presence_flags: 0,
            tm_span_count: 0,
            primary_class: TopoProteinClass::Globular as u8,
            label_tier: LabelSourceTier::Gold269 as u8,
            coarse_tax: CoarseTaxonomy::Euk as u8,
            cv_fold: 0,
            afdb_mean_plddt: 255,
            slab_source: SlabSourceKind::None as u8,
            cluster_source: 1,
            lineage_tax6: LineageTax6::EukNonPlastid as u8,
            v5_supervision_flags:
                pvault_topo_train::types::v5_supervision_flags::HAS_TOPOLOGY_CRF_LABEL,
            ..RawTopoRecord::default()
        },
        aa_u8: vec![0u8; 20],
        label_mask_u16: vec![crf_state::INSIDE; 20],
        col_flags_u8: vec![0u8; 20],
        msa_profile_f32: vec![0.0f32; 20 * MSA_PROFILE_CHANNELS],
        struct_3d_f32: vec![0.0f32; 20 * STRUCT_3D_CHANNELS],
    };
    builder.push(&item).expect("push");
    let (tmp_path, final_name) = staging.register_shard(0);
    let entry = builder
        .write_staged_file(&tmp_path, final_name)
        .expect("write");

    // Induce a quarantine overlap -> verify_staged_shards_zero_leakage MUST fail closed!
    let mut poisoned_q = QuarantineIndex::default();
    poisoned_q.u30_clusters.insert(42);
    assert!(verify_staged_shards_zero_leakage(&staging.staged_paths(), &poisoned_q).is_err());

    // Clean quarantine passes and commits atomically, pruning stale shard_001.pvtshd.
    let clean_q = QuarantineIndex::default();
    let rec = verify_staged_shards_zero_leakage(&staging.staged_paths(), &clean_q).expect("clean");
    assert!(rec.is_zero());

    let mut manifest = TopoTrainManifest::empty_shell(
        pvault_topo_train::features_3d::SlabConfidenceGate::default(),
    );
    manifest.shards.push(entry);
    staging.commit(&manifest).expect("commit");
    assert!(dir.path().join("shard_000.pvtshd").exists());
    assert!(dir.path().join("manifest.json").exists());
    assert!(
        !stale.exists(),
        "stale trailing shard must be pruned on commit"
    );

    // Flip 1 byte in section data -> reader must reject via CRC32C!
    let mut bytes = fs::read(dir.path().join("shard_000.pvtshd")).expect("read shard");
    let view = PvtshdShardView::parse_and_validate(&bytes).expect("valid");
    assert_eq!(view.accession(0), Some("P00001"));
    let last = bytes.len() - 65;
    bytes[last] ^= 0xFF;
    assert!(PvtshdShardView::parse_and_validate(&bytes).is_err());
}

fn build_synthetic_tax(dir: &Path) -> PathBuf {
    let td = dir.join("taxdump");
    fs::create_dir_all(&td).expect("mkdir taxdump");
    fs::write(
        td.join("nodes.dmp"),
        "1\t|\t1\t|\tno rank\t|\n\
         2\t|\t1\t|\tsuperkingdom\t|\n\
         562\t|\t2\t|\tspecies\t|\n\
         2759\t|\t1\t|\tsuperkingdom\t|\n\
         9606\t|\t2759\t|\tspecies\t|\n",
    )
    .expect("nodes.dmp");
    fs::write(
        td.join("names.dmp"),
        "1\t|\troot\t|\t\t|\tscientific name\t|\n\
         2\t|\tBacteria\t|\t\t|\tscientific name\t|\n\
         562\t|\tEscherichia coli\t|\t\t|\tscientific name\t|\n\
         2759\t|\tEukaryota\t|\t\t|\tscientific name\t|\n\
         9606\t|\tHomo sapiens\t|\t\t|\tscientific name\t|\n",
    )
    .expect("names.dmp");
    let pvtax = dir.join("tax.pvtax");
    let src = TaxonomyInputSource::detect(&td).expect("detect tax");
    TaxPvtaxBuilder::build_to_file(&src, &pvtax, "2026_01").expect("build pvtax");
    pvtax
}

fn make_chain_input(
    acc: &str,
    src: StructureSource,
    span_start: u16,
    seq: Vec<Residue>,
    quality_q: Option<Vec<u8>>,
) -> P3dChainInput {
    let len_u16 = u16::try_from(seq.len()).expect("len");
    let angles = vec![(-1.05f32, -0.75f32, core::f32::consts::PI); seq.len()];
    let atoms = synthesize_ideal_backbone(&seq, &angles);
    let states_3di = extract_3di_sequence(&atoms);
    let mut state0_frame = AnchoredTorsionFrame::from_cartesian(&seq, &atoms, None).expect("frame");
    if let Some(q) = quality_q {
        state0_frame.quality_q = q;
    }
    P3dChainInput {
        accession: acc.to_owned(),
        secondary_accession: None,
        description: "Synthetic topo-train chain".to_owned(),
        tax_id: TaxId::new(9606),
        span: CanonicalSpan0::from_raw(span_start, len_u16).expect("span"),
        resolution: if src.is_experimental() {
            ExperimentalResolution::from_angstroms(2.0)
        } else {
            None
        },
        source: src,
        col0_quality_q: if src.is_experimental() { 40 } else { 90 },
        col1_worst_quality_q: if src.is_experimental() { 20 } else { 85 },
        residues: seq,
        states_3di,
        state0_frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    }
}

#[test]
fn test_afdb_shortcut_guard_and_pdb_mobile_bfactor_and_chimeric_exact_acc() {
    let dir = tempfile::tempdir().expect("tempdir");
    let seq = make_seq("ACDEFGHIKLMNPQRSTVWY", 60);
    let p3d_path = dir.path().join("guard.p3d");
    let mut pw = StructureVaultWriter::new().with_spool_dir(dir.path());
    // 1. N-truncated WwPdb chain (span_start = 20) with mobile high-B tail (`q = 200` => B=100A^2).
    let mut pdb_q = vec![40u8; 40];
    for slot in &mut pdb_q[30..40] {
        *slot = 240; // B = 120 A^2, extreme mobile outlier (z > 3.5 && B >= 80)
    }
    pw.add_chain(make_chain_input(
        "P11111",
        StructureSource::WwPdb,
        20,
        seq[20..60].to_vec(),
        Some(pdb_q),
    ))
    .expect("add pdb");
    // 2. Full-length AFDB chain (span_start = 0).
    pw.add_chain(make_chain_input(
        "P11111",
        StructureSource::AfdbSwissProt,
        0,
        seq.clone(),
        Some(vec![92u8; 60]),
    ))
    .expect("add afdb");
    // 3. Truncated AFDB chain (span_start = 10) for P22222 -> MUST be rejected for 3D features!
    pw.add_chain(make_chain_input(
        "P22222",
        StructureSource::AfdbSwissProt,
        10,
        seq[10..60].to_vec(),
        Some(vec![92u8; 50]),
    ))
    .expect("add trunc afdb");
    pw.finish(&p3d_path).expect("finish p3d");

    let reader =
        pvault_storage::p3d::reader::StructureVaultReader::open_path(&p3d_path).expect("open p3d");
    let cids = reader.resolve_join(pvault_storage::p3d::format::CrossTableJoinKey::ByAccession(
        "P11111",
    ));
    let mut saw_pdb = false;
    let mut saw_afdb = false;
    for cid in cids {
        let mut chain = reader.load_chain(cid).expect("load");
        let atoms = chain
            .ensemble
            .state0
            .reconstruct_full(&chain.residues)
            .expect("reconstruct");
        if chain.source.is_experimental() {
            saw_pdb = true;
            // PDB100 MUST NEVER produce 3D input features!
            assert!(extract_strict_full_length_afdb_features(&chain, &atoms, &seq).is_none());
            // Verify chimeric foreign-partner ExactAccession rejection (`ref_segments` only lists FOREIGN1).
            chain.ref_segments.push(RawRefSeqSegment {
                ref_accession: RawRefSeqSegment::encode_ref_accession("FOREIGN1").expect("enc"),
                chain_atom_start: 0,
                chain_atom_end: 40,
                ref_start_1based: 1,
                ref_end_1based: 40,
                flags: 1,
                reserved: [0; 7],
            });
            assert!(
                evaluate_chain_slab(&chain, &atoms, "P11111", &seq, SlabSourceKind::Pdb100)
                    .is_none(),
                "Chimeric chain lacking ExactAccession(P11111) must be rejected"
            );
        } else {
            saw_afdb = true;
            let feats = extract_strict_full_length_afdb_features(&chain, &atoms, &seq)
                .expect("full-length AFDB features");
            assert_eq!(feats.has_3d_col.len(), 60);
            assert!(feats.has_3d_col.iter().all(|&v| v));
        }
    }
    assert!(saw_pdb && saw_afdb);

    // Truncated AFDB must fail strict full-length feature extraction.
    let cids2 = reader.resolve_join(pvault_storage::p3d::format::CrossTableJoinKey::ByAccession(
        "P22222",
    ));
    for cid in cids2 {
        let chain = reader.load_chain(cid).expect("load");
        let atoms = chain
            .ensemble
            .state0
            .reconstruct_full(&chain.residues)
            .expect("reconstruct");
        assert!(extract_strict_full_length_afdb_features(&chain, &atoms, &seq).is_none());
    }
}

struct SyntheticEndToEndFixture {
    u30_path: PathBuf,
    sprot_path: PathBuf,
    p3d_path: PathBuf,
    pvtax_path: PathBuf,
    sorting_tsv: PathBuf,
    soluble_tsv: PathBuf,
    exc_tsv: PathBuf,
    exc_fasta: PathBuf,
}

fn write_synthetic_vaults(
    dir: &Path,
    singles: &[(&str, &Vec<Residue>)],
    seq_q_hash_renamed: &[Residue],
    seq_q_sibling: &[Residue],
) -> (PathBuf, PathBuf) {
    let sprot_path = dir.join("sprot.pvault");
    let u30_path = dir.join("u30.pvault");
    let mut sw = VaultWriter::new(TopologyMode::Monolithic);
    let mut uw = VaultWriter::new(TopologyMode::Monolithic);

    for &(acc, seq) in singles {
        let len_u16 = u16::try_from(seq.len()).expect("len");
        let make_cl = |prefix: String| IngestCluster {
            family_accession: String::new(),
            family_id_name: String::new(),
            centroid: seq.clone(),
            col_entropy_bins: vec![EntropyBin::from_u2(0); seq.len()],
            members: vec![IngestMember::centroid(
                prefix,
                "test".to_owned(),
                TaxId::new(9606),
                len_u16,
            )],
        };
        sw.add_cluster(make_cl(format!("sp|{acc}|TEST")))
            .expect("sprot cluster");
        uw.add_cluster(make_cl(format!("UniRef100_{acc}")))
            .expect("u30 cluster");
    }

    for (acc, seq) in [("Q9REN1", seq_q_hash_renamed), ("Q9SIB1", seq_q_sibling)] {
        sw.add_cluster(IngestCluster {
            family_accession: String::new(),
            family_id_name: String::new(),
            centroid: seq.to_vec(),
            col_entropy_bins: vec![EntropyBin::from_u2(0); seq.len()],
            members: vec![IngestMember::centroid(
                format!("sp|{acc}|TEST"),
                "test".to_owned(),
                TaxId::new(9606),
                u16::try_from(seq.len()).expect("len"),
            )],
        })
        .expect("sprot ren/sib");
    }
    let sib_delta = SequenceDelta {
        start_pos: 0,
        ops: vec![
            DeltaOp::Match {
                len: std::num::NonZeroU16::new(83).expect("83"),
            },
            DeltaOp::Delete {
                len: std::num::NonZeroU16::new(1).expect("1"),
            },
        ],
    };
    uw.add_cluster(IngestCluster {
        family_accession: String::new(),
        family_id_name: String::new(),
        centroid: seq_q_hash_renamed.to_vec(),
        col_entropy_bins: vec![EntropyBin::from_u2(0); seq_q_hash_renamed.len()],
        members: vec![
            IngestMember::centroid(
                "UniRef100_Q9REN1".to_owned(),
                "renamed".to_owned(),
                TaxId::new(9606),
                u16::try_from(seq_q_hash_renamed.len()).expect("len"),
            ),
            IngestMember::aligned_member(
                "UniRef100_Q9SIB1".to_owned(),
                "sibling".to_owned(),
                TaxId::new(9606),
                u16::try_from(seq_q_sibling.len()).expect("len"),
                98,
                98,
                sib_delta,
            ),
        ],
    })
    .expect("u30 shared cluster");

    sw.finish(&sprot_path).expect("finish sprot");
    uw.finish(&u30_path).expect("finish u30");
    (sprot_path, u30_path)
}

fn build_synthetic_e2e_fixture(dir: &Path) -> SyntheticEndToEndFixture {
    let pvtax_path = build_synthetic_tax(dir);
    let seq_glob = make_seq("ACDEFGHIKLMNPQRSTVWY", 85);
    let seq_sp = make_seq("MKLLLLLLLLLLLLLAAAQEDKRS", 90);
    let seq_tm_nonrule = make_seq("MDKRSQAAALLLLLLLLLLLLLLLIIIVVVGGKRSQ", 95);
    let seq_q_acc = make_seq("MHHWWFFYYCCPPGGNNTT", 82);
    let seq_q_hash_renamed = make_seq("MTTTTQQQQEEEERRRRDDDD", 84);
    let seq_q_sibling = seq_q_hash_renamed[..83].to_vec();
    let seq_rule_tm_plus_sp = make_seq("MKKLLLLLLAAASQDEKRSQVVV", 88);
    let seq_mixed_tm = make_seq("MDEKRSQLLLLLLVVVVVVIII", 86);
    let seq_all_x = vec![Residue::X; 40];

    let (sprot_path, u30_path) = write_synthetic_vaults(
        dir,
        &[
            ("P00001", &seq_glob),
            ("P00002", &seq_sp),
            ("P00003", &seq_tm_nonrule),
            ("Q9ACC1", &seq_q_acc),
            ("P00004", &seq_rule_tm_plus_sp),
            ("P00005", &seq_mixed_tm),
            ("P0000X", &seq_all_x),
        ],
        &seq_q_hash_renamed,
        &seq_q_sibling,
    );

    let p3d_path = dir.join("structs.p3d");
    let mut pw = StructureVaultWriter::new().with_spool_dir(dir);
    pw.add_chain(make_chain_input(
        "P00001",
        StructureSource::AfdbSwissProt,
        0,
        seq_glob.clone(),
        Some(vec![94u8; seq_glob.len()]),
    ))
    .expect("add afdb P00001");
    pw.add_chain(make_chain_input(
        "P00002",
        StructureSource::WwPdb,
        18,
        seq_sp[18..].to_vec(),
        None,
    ))
    .expect("add pdb P00002");
    pw.finish(&p3d_path).expect("finish p3d");

    let (sorting_tsv, soluble_tsv, exc_tsv, exc_fasta) = write_synthetic_e2e_tsvs(
        dir,
        &[
            seq_glob.len(),
            seq_sp.len(),
            seq_tm_nonrule.len(),
            seq_rule_tm_plus_sp.len(),
            seq_mixed_tm.len(),
            seq_all_x.len(),
            seq_q_acc.len(),
            seq_q_hash_renamed.len(),
            seq_q_sibling.len(),
        ],
        &seq_q_hash_renamed,
    );

    SyntheticEndToEndFixture {
        u30_path,
        sprot_path,
        p3d_path,
        pvtax_path,
        sorting_tsv,
        soluble_tsv,
        exc_tsv,
        exc_fasta,
    }
}

fn write_synthetic_e2e_tsvs(
    dir: &Path,
    lens: &[usize; 9],
    seq_q_hash_renamed: &[Residue],
) -> (PathBuf, PathBuf, PathBuf, PathBuf) {
    let sorting_tsv = dir.join("sorting.tsv");
    fs::write(
        &sorting_tsv,
        format!(
            "Entry\tEntry Name\tOrganism (ID)\tSignal peptide\tTransit peptide\tTransmembrane\tTopological domain\tIntramembrane\tLipidation\tSubcellular location [CC]\tKeywords\tPDB\tLength\n\
             P00002\tSP_HUMAN\t9606\tSIGNAL 1..18; /evidence=\"ECO:0000269\"\t\t\t\t\t\tSecreted\tSignal\t\t{}\n\
             P00003\tTM_HUMAN\t9606\t\t\tTRANSMEM 10..30; /note=\"Helical\"; /evidence=\"ECO:0000305\"\tTOPO_DOM 1..9; /note=\"Cytoplasmic\"; /evidence=\"ECO:0000305\"; TOPO_DOM 31..95; /note=\"Extracellular\"; /evidence=\"ECO:0000305\"\t\t\tMembrane\tTransmembrane\t\t{}\n\
             P00004\tRULETM_HUMAN\t9606\tSIGNAL 1..16; /evidence=\"ECO:0000269\"\t\tTRANSMEM 40..60; /note=\"Helical\"; /evidence=\"ECO:0000255\"\t\t\t\tMembrane\tSignal;Transmembrane\t\t{}\n\
             P00005\tMIXTM_HUMAN\t9606\t\t\tTRANSMEM 10..30; /note=\"Helical\"; /evidence=\"ECO:0000305\"; TRANSMEM 50..70; /note=\"Helical\"; /evidence=\"ECO:0000255\"\t\t\t\tMembrane\tTransmembrane\t\t{}\n\
             P0000X\tALLX_HUMAN\t9606\tSIGNAL 1..15; /evidence=\"ECO:0000269\"\t\t\t\t\t\tSecreted\tSignal\t\t{}\n\
             Q9ACC1\tQACC_HUMAN\t9606\tSIGNAL 1..16; /evidence=\"ECO:0000269\"\t\t\t\t\t\tSecreted\tSignal\t\t{}\n\
             Q9REN1\tQREN_HUMAN\t9606\tSIGNAL 1..16; /evidence=\"ECO:0000269\"\t\t\t\t\t\tSecreted\tSignal\t\t{}\n\
             Q9SIB1\tQSIB_HUMAN\t9606\tSIGNAL 1..16; /evidence=\"ECO:0000269\"\t\t\t\t\t\tSecreted\tSignal\t\t{}\n",
            lens[1], lens[2], lens[3], lens[4], lens[5], lens[6], lens[7], lens[8],
        ),
    )
    .expect("write sorting.tsv");

    let soluble_tsv = dir.join("soluble.tsv");
    fs::write(
        &soluble_tsv,
        format!(
            "Entry\tEntry Name\tOrganism (ID)\tSubcellular location [CC]\tKeywords\tPDB\tLength\n\
             P00001\tGLOB_HUMAN\t9606\tSUBCELLULAR LOCATION: Cytoplasm {{ECO:0000269|PubMed:1}}.\tCytoplasm\t\t{}\n\
             P9IMP1\tIMP_HUMAN\t9606\tSUBCELLULAR LOCATION: Cytoplasm {{ECO:0000269|PubMed:1}}. Cell membrane {{ECO:0000269|PubMed:1}}.\tCytoplasm;Membrane\t\t80\n",
            lens[0],
        ),
    )
    .expect("write soluble.tsv");

    let exc_tsv = dir.join("oracle.tsv");
    fs::write(&exc_tsv, "Entry\tSequence\nQ9ACC1\tMHHWWFFYYCCPPGGNNTT\n").expect("write exc tsv");
    let exc_fasta = dir.join("oracle.3line.fasta");
    let ren_str = seq_to_string(seq_q_hash_renamed);
    let lbl_str = format!(">{}", "U".repeat(ren_str.len() - 1));
    fs::write(&exc_fasta, format!(">OLD999|M+T|1\n{ren_str}\n{lbl_str}\n"))
        .expect("write exc fasta");

    (sorting_tsv, soluble_tsv, exc_tsv, exc_fasta)
}

#[test]
fn test_end_to_end_synthetic_pipeline_zero_leakage_anti_tm_poisoning_and_numpy() {
    let dir = tempfile::tempdir().expect("tempdir");
    let fx = build_synthetic_e2e_fixture(dir.path());
    let out_dir = dir.path().join("out_shards");
    let audit_md = dir.path().join("bias_audit.md");
    let exclude_tsvs = [fx.exc_tsv];
    let exclude_fastas = [fx.exc_fasta];
    let mut cfg = TopoExtractConfig::with_defaults(TopoExtractPaths {
        u30_vault: &fx.u30_path,
        sprot_vault: &fx.sprot_path,
        p3d_vault: &fx.p3d_path,
        tax_pvtax: &fx.pvtax_path,
        sorting_tm_tsv: &fx.sorting_tsv,
        soluble_pe1_tsv: &fx.soluble_tsv,
        exclude_tsvs: &exclude_tsvs,
        exclude_fastas: &exclude_fastas,
        out_dir: &out_dir,
    });
    cfg.msa_mode = MsaExtractMode::PrimaryCluster;
    cfg.shard_format = PvtshdFormatVersion::V3;
    cfg.bias_audit_report_path = Some(&audit_md);

    let manifest = run_topo_extract_pipeline(&cfg).expect("run pipeline");
    assert_eq!(manifest.coverage.total_proteins, 3);
    assert_eq!(manifest.coverage.with_afdb_3d_features, 1);
    assert_eq!(manifest.coverage.pdb_3d_feature_count, 0);
    assert_eq!(manifest.coverage.afdb_nterm_truncated_count, 0);
    assert!(manifest.quarantine.post_build_verification.is_zero());
    assert_eq!(manifest.skipped.skipped_quarantined, 3);
    assert_eq!(manifest.skipped.skipped_rule_only_without_slab, 1);
    assert_eq!(manifest.skipped.skipped_mixed_rule_tm, 1);
    assert_eq!(manifest.skipped.skipped_no_canonical_aa, 1);
    assert_eq!(manifest.skipped.skipped_impure_soluble_negative, 1);
    assert!(audit_md.exists());

    // Validate shard contents via zero-copy PvtshdShardView.
    let shard_path = out_dir.join("shard_000.pvtshd");
    let shard_bytes = fs::read(&shard_path).expect("read shard");
    let view = PvtshdShardView::parse_and_validate(&shard_bytes).expect("validate shard");
    let accs: Vec<&str> = (0..view.records.len())
        .filter_map(|i| view.accession(i))
        .collect();
    assert_eq!(accs, vec!["P00001", "P00002", "P00003"]);
    assert_ne!(
        view.records[0].presence_flags & presence_flags::HAS_3D_FEATURES,
        0
    );
    assert_eq!(
        view.records[1].presence_flags & presence_flags::HAS_3D_FEATURES,
        0
    );
    let p2_start = usize::try_from(view.records[1].res_offset).expect("off");
    let p2_len = usize::from(view.records[1].seq_len);
    assert!(
        view.col_flags_u8[p2_start..p2_start + p2_len]
            .iter()
            .all(|&f| (f & col_flags::HAS_3D_COL) == 0)
    );

    verify_python_numpy_zerocopy(&out_dir.join("manifest.json"), &shard_path);
}

fn verify_python_numpy_zerocopy(manifest_path: &Path, shard_path: &Path) {
    const PY_SCRIPT: &str = concat!(
        "import json, mmap, sys; import numpy as np\n",
        "m = json.load(open(sys.argv[1]))\n",
        "s = m['shards'][0]\n",
        "s3d_ch = int(m['struct3d_channels'])\n",
        "expected_magic = m['format_magic'].encode('ascii')\n",
        "with open(sys.argv[2], 'rb') as f:\n",
        "    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)\n",
        "    assert mm[:8] == expected_magic\n",
        "    secs = {sec['name']: sec for sec in s['sections']}\n",
        "    aa = np.frombuffer(mm, dtype=np.uint8, count=s['total_residues'], offset=secs['aa_u8']['offset'])\n",
        "    lm = np.frombuffer(mm, dtype=np.uint16, count=s['total_residues'], offset=secs['label_mask_u16']['offset'])\n",
        "    msa = np.frombuffer(mm, dtype=np.float32, count=s['total_residues']*22, offset=secs['msa_profile_f32']['offset']).reshape(-1, 22)\n",
        "    s3d = np.frombuffer(mm, dtype=np.float32, count=s['total_residues']*s3d_ch, offset=secs['struct_3d_f32']['offset']).reshape(-1, s3d_ch)\n",
        "    assert aa.shape == (s['total_residues'],)\n",
        "    assert s3d.shape == (s['total_residues'], s3d_ch)\n",
        "    assert np.all(lm > 0) and np.all((lm & np.uint16(0xE000)) == 0)\n",
        "    assert np.all(np.isfinite(msa)) and np.all(np.isfinite(s3d))\n",
        "    del aa, lm, msa, s3d\n",
        "    mm.close()\n",
    );
    let py_check = Command::new("python3")
        .arg("-c")
        .arg(PY_SCRIPT)
        .arg(manifest_path)
        .arg(shard_path)
        .output();
    if let Ok(out) = py_check
        && !out.status.success()
    {
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("No module named 'numpy'"),
            "Python numpy.frombuffer zero-copy verification failed: {stderr}"
        );
    }
}

#[test]
fn test_length_mismatch_oracle_still_propagates_transitive_cluster_quarantine() {
    let dir = tempfile::tempdir().expect("tempdir");
    let fx = build_synthetic_e2e_fixture(dir.path());
    // Drift Q9REN1's TSV Length so it triggers `DecodeSkip::LengthMismatch`: its exact
    // `SeqHash64` MUST still propagate its shared `uniref30` cluster to quarantine `Q9SIB1`!
    let drifted_sorting = fs::read_to_string(&fx.sorting_tsv)
        .expect("read sorting")
        .replace(
            "Q9REN1\tQREN_HUMAN\t9606\tSIGNAL 1..16; /evidence=\"ECO:0000269\"\t\t\t\t\t\tSecreted\tSignal\t\t84\n",
            "Q9REN1\tQREN_HUMAN\t9606\tSIGNAL 1..16; /evidence=\"ECO:0000269\"\t\t\t\t\t\tSecreted\tSignal\t\t89\n",
        );
    let sorting_drift_path = dir.path().join("sorting_drifted.tsv");
    fs::write(&sorting_drift_path, drifted_sorting).expect("write drifted");

    let out_dir = dir.path().join("out_drift");
    let exclude_tsvs = [fx.exc_tsv];
    let exclude_fastas = [fx.exc_fasta];
    let mut cfg = TopoExtractConfig::with_defaults(TopoExtractPaths {
        u30_vault: &fx.u30_path,
        sprot_vault: &fx.sprot_path,
        p3d_vault: &fx.p3d_path,
        tax_pvtax: &fx.pvtax_path,
        sorting_tm_tsv: &sorting_drift_path,
        soluble_pe1_tsv: &fx.soluble_tsv,
        exclude_tsvs: &exclude_tsvs,
        exclude_fastas: &exclude_fastas,
        out_dir: &out_dir,
    });
    cfg.msa_mode = MsaExtractMode::PrimaryCluster;
    cfg.shard_format = PvtshdFormatVersion::V3;

    let manifest = run_topo_extract_pipeline(&cfg).expect("run drifted pipeline");
    assert_eq!(manifest.skipped.skipped_length_mismatch, 1);
    assert_eq!(
        manifest.coverage.total_proteins, 3,
        "Q9SIB1 must still be quarantined via Q9REN1's transitive cluster closure"
    );
    assert!(manifest.quarantine.post_build_verification.is_zero());
}

#[test]
fn test_prokaryotic_lipoprotein_uncertain_cleavage_never_falls_through_to_sec_spi() {
    let dir = tempfile::tempdir().expect("tempdir");
    let pvtax = build_synthetic_tax(dir.path());
    let seq_lipo_uncertain = make_seq("MKLLLLLLLLLLLLLAAACQEDKRS", 80);
    let seq_lipo_bad_p1 = make_seq("MKLLLLLLLLLLLLLAAAAQEDKRS", 80);
    let seq_clean_sp = make_seq("MKLLLLLLLLLLLLLAAAQEDKRST", 80);

    let (sprot_path, u30_path) = write_synthetic_vaults(
        dir.path(),
        &[
            ("B00001", &seq_lipo_uncertain),
            ("B00002", &seq_lipo_bad_p1),
            ("B00003", &seq_clean_sp),
        ],
        &make_seq("MTTTTQQQQEEEERRRRDDDD", 84),
        &make_seq("MTTTTQQQQEEEERRRRDDDD", 83),
    );
    let p3d_path = dir.path().join("empty.p3d");
    let mut pw = StructureVaultWriter::new().with_spool_dir(dir.path());
    pw.add_chain(make_chain_input(
        "B00003",
        StructureSource::AfdbSwissProt,
        0,
        seq_clean_sp.clone(),
        Some(vec![92u8; seq_clean_sp.len()]),
    ))
    .expect("add afdb");
    pw.finish(&p3d_path).expect("finish p3d");

    let sorting_tsv = dir.path().join("lipo_sorting.tsv");
    fs::write(
        &sorting_tsv,
        "Entry\tEntry Name\tOrganism (ID)\tSignal peptide\tTransit peptide\tTransmembrane\tTopological domain\tIntramembrane\tLipidation\tSubcellular location [CC]\tKeywords\tPDB\tLength\n\
         B00001\tLIPO1_ECOLI\t562\tSIGNAL 1..?; /evidence=\"ECO:0000305\"\t\t\t\t\tLIPID 19; /note=\"N-palmitoyl cysteine\"; /evidence=\"ECO:0000305\"\tCell outer membrane\tLipoprotein;Signal\t\t80\n\
         B00002\tLIPO2_ECOLI\t562\tSIGNAL 1..18; /evidence=\"ECO:0000269\"\t\t\t\t\t\tCell outer membrane\tLipoprotein;Signal\t\t80\n\
         B00003\tSPI_ECOLI\t562\tSIGNAL 1..18; /evidence=\"ECO:0000269\"\t\t\t\t\t\tPeriplasm\tSignal\t\t80\n",
    )
    .expect("write lipo_sorting");
    let soluble_tsv = dir.path().join("empty_soluble.tsv");
    fs::write(
        &soluble_tsv,
        "Entry\tEntry Name\tOrganism (ID)\tSubcellular location [CC]\tKeywords\tPDB\tLength\n",
    )
    .expect("write empty_soluble");

    let out_dir = dir.path().join("out_lipo");
    let mut cfg = TopoExtractConfig::with_defaults(TopoExtractPaths {
        u30_vault: &u30_path,
        sprot_vault: &sprot_path,
        p3d_vault: &p3d_path,
        tax_pvtax: &pvtax,
        sorting_tm_tsv: &sorting_tsv,
        soluble_pe1_tsv: &soluble_tsv,
        exclude_tsvs: &[],
        exclude_fastas: &[],
        out_dir: &out_dir,
    });
    cfg.msa_mode = MsaExtractMode::PrimaryCluster;

    let manifest = run_topo_extract_pipeline(&cfg).expect("run lipo pipeline");
    assert_eq!(
        manifest.coverage.total_proteins, 1,
        "only genuine non-lipoprotein B00003 may enter Sec/SPI; B00001 and B00002 must fail closed"
    );
    let shard_bytes = fs::read(out_dir.join("shard_000.pvtshd")).expect("read shard");
    let view = PvtshdShardView::parse_and_validate(&shard_bytes).expect("view");
    assert_eq!(view.accession(0), Some("B00003"));
}

#[test]
fn test_pvtshd01_and_pvtshd02_dual_read_and_mismatch_rejection() {
    let dir = tempfile::tempdir().expect("tempdir");
    let make_item = |s3d_ch: usize| ExtractedProteinItem {
        accession: "P90001".to_owned(),
        record: RawTopoRecord {
            seq_hash64: 0xDEAD_BEEF,
            cluster_id: 100,
            sprot_cluster_id: 200,
            tax_id: 9606,
            msa_depth: 1,
            n_eff: 1.0,
            slab_orientation_score: 22.0,
            seq_len: 20,
            cleavage_pos: 16,
            presence_flags: presence_flags::HAS_SEC_SPI
                | presence_flags::HAS_EXACT_CLEAVAGE
                | presence_flags::HAS_GOLD269_CLEAVAGE,
            tm_span_count: 0,
            primary_class: TopoProteinClass::SecSpi as u8,
            label_tier: LabelSourceTier::Gold269 as u8,
            coarse_tax: CoarseTaxonomy::Euk as u8,
            cv_fold: 0,
            afdb_mean_plddt: 90,
            slab_source: SlabSourceKind::None as u8,
            cluster_source: 1,
            ..RawTopoRecord::default()
        },
        aa_u8: vec![0u8; 20],
        label_mask_u16: vec![crf_state::OUTSIDE; 20],
        col_flags_u8: vec![col_flags::HAS_3D_COL; 20],
        msa_profile_f32: vec![0.0f32; 20 * MSA_PROFILE_CHANNELS],
        struct_3d_f32: vec![0.5f32; 20 * s3d_ch],
    };

    // 1. Write & validate legacy PVTSHD01 (6 3D channels).
    let mut b1 = PvtshdShardBuilder::new_with_version(0, PvtshdFormatVersion::V1);
    b1.push(&make_item(STRUCT_3D_CHANNELS_V1)).expect("push v1");
    let p1 = dir.path().join("v1.pvtshd");
    b1.write_staged_file(&p1, "shard_000.pvtshd".to_owned())
        .expect("write v1");
    let bytes1 = fs::read(&p1).expect("read v1");
    let v1 = PvtshdShardView::parse_and_validate(&bytes1).expect("parse v1");
    assert_eq!(v1.format, PvtshdFormatVersion::V1);
    assert_eq!(v1.header.magic, PVTSHD_V1_MAGIC);
    assert_eq!(v1.header.struct3d_channels, 6);
    assert_eq!(v1.struct_3d_f32.len(), 20 * STRUCT_3D_CHANNELS_V1);

    // 2. Write & validate PVTSHD02 (10 3D channels + HAS_GOLD269_CLEAVAGE).
    let mut b2 = PvtshdShardBuilder::new_with_version(0, PvtshdFormatVersion::V2);
    b2.push(&make_item(STRUCT_3D_CHANNELS_V2)).expect("push v2");
    let p2 = dir.path().join("v2.pvtshd");
    b2.write_staged_file(&p2, "shard_000.pvtshd".to_owned())
        .expect("write v2");
    let mut bytes2 = fs::read(&p2).expect("read v2");
    let v2 = PvtshdShardView::parse_and_validate(&bytes2).expect("parse v2");
    assert_eq!(v2.format, PvtshdFormatVersion::V2);
    assert_eq!(v2.header.magic, PVTSHD_V2_MAGIC);
    assert_eq!(v2.header.struct3d_channels, 10);
    assert_eq!(v2.struct_3d_f32.len(), 20 * STRUCT_3D_CHANNELS_V2);
    assert_ne!(
        v2.records[0].presence_flags & presence_flags::HAS_GOLD269_CLEAVAGE,
        0
    );

    // 3. Mismatched (PVTSHD02, version=2, struct3d_channels=6) must fail closed even with valid CRC!
    let mut bad_hdr: RawTopoShardHeader = *bytemuck::from_bytes(&bytes2[..256]);
    bad_hdr.struct3d_channels = 6;
    bad_hdr.header_crc32c = bad_hdr.compute_header_crc32c();
    bytes2[..256].copy_from_slice(bytemuck::bytes_of(&bad_hdr));
    assert!(PvtshdShardView::parse_and_validate(&bytes2).is_err());

    // 4. Mismatched (PVTSHD01, version=1, struct3d_channels=10) must fail closed!
    let mut bad_v1 = bytes1;
    let mut bad_hdr1: RawTopoShardHeader = *bytemuck::from_bytes(&bad_v1[..256]);
    bad_hdr1.struct3d_channels = 10;
    bad_hdr1.header_crc32c = bad_hdr1.compute_header_crc32c();
    bad_v1[..256].copy_from_slice(bytemuck::bytes_of(&bad_hdr1));
    assert!(PvtshdShardView::parse_and_validate(&bad_v1).is_err());
}

fn build_v2_slab_test_chain(
    dir: &Path,
) -> (
    Vec<Residue>,
    Vec<BackboneResidueAtoms>,
    pvault_storage::p3d::format::ResolvedP3dChain,
) {
    // +Z flank (z in [+15, +30]) has 4 Lys/Arg; -Z flank (z in [-30, -15]) has 1 Arg.
    let mut residues = vec![Residue::A; 30];
    residues[0] = Residue::R;
    residues[25] = Residue::K;
    residues[26] = Residue::R;
    residues[27] = Residue::K;
    residues[28] = Residue::R;
    let mut atoms: Vec<BackboneResidueAtoms> = (0..30)
        .map(|i| {
            #[expect(
                clippy::cast_precision_loss,
                reason = "small synthetic test index 0..30 fits exactly in f32"
            )]
            let z = -22.0_f32 + (i as f32) * 1.65;
            BackboneResidueAtoms {
                n: [0.0, 0.0, z - 0.5],
                ca: [0.0, 0.0, z],
                c: [0.0, 0.0, z + 0.5],
                o: [0.8, 0.0, z + 0.5],
                cb: [1.0, 0.0, z],
            }
        })
        .collect();
    atoms[15].ca = [f32::NAN, 0.0, 0.0];

    let p3d_path = dir.join("v2_ch.p3d");
    let mut pw = StructureVaultWriter::new().with_spool_dir(dir);
    pw.add_chain(make_chain_input(
        "P88888",
        StructureSource::AfdbSwissProt,
        0,
        residues.clone(),
        Some(vec![91u8; residues.len()]),
    ))
    .expect("add afdb");
    pw.finish(&p3d_path).expect("finish");
    let reader = pvault_storage::p3d::reader::StructureVaultReader::<
        pvault_storage::p3d::backend::LocalP3dMmapStorage,
    >::open_path(&p3d_path)
    .expect("open");
    let chain = reader
        .load_chain(pvault_core::types::P3dChainId::new(0).expect("cid"))
        .expect("load");
    (residues, atoms, chain)
}

#[test]
fn test_afdb_v2_slab_channels_and_positive_inside_normal_flip_invariance() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (residues, atoms, chain) = build_v2_slab_test_chain(dir.path());
    let dssp = vec![SecondaryStructure::Helix; residues.len()];
    let hse = vec![8u8; residues.len()];

    let extract_with = |slab: &MembraneSlabResult| {
        extract_strict_full_length_afdb_features_v2(&AfdbV2FeatureInputs {
            chain: &chain,
            atoms: &atoms,
            precursor: &residues,
            dssp_states: &dssp,
            hse_up: &hse,
            slab,
        })
        .expect("v2 feats")
    };

    // 1. Soluble slab -> ch6..9 strictly 0.0 everywhere, !has_3d_col zeros all 10 channels.
    let f_sol = extract_with(&MembraneSlabResult::soluble());
    for i in 0..30 {
        let base = i * STRUCT_3D_CHANNELS_V2;
        assert_eq!(&f_sol.struct_3d[base + 6..base + 10], &[0.0; 4]);
    }
    assert!(!f_sol.has_3d_col[15]);
    assert_eq!(
        &f_sol.struct_3d[15 * STRUCT_3D_CHANNELS_V2..16 * STRUCT_3D_CHANNELS_V2],
        &[0.0; 10]
    );

    // 2. AlphaTm slab with +Z normal: +Z has 4 K+R > 1 K+R on -Z -> signed_sign == -1.0.
    let alpha_pos = MembraneSlabResult {
        class: MembraneSlabClass::AlphaTm,
        normal: [0.0, 0.0, 1.0],
        z_center_a: 0.0,
        half_thickness_a: 15.0,
        slab_orientation_score: 30.0,
        spans: vec![MembraneSlabSpan {
            start_1based: 5,
            end_1based: 24,
            secondary_structure: SecondaryStructure::Helix,
            axial_span_a: 28.0,
            tilt_deg: 5.0,
            lipid_exposure_score: 30.0,
        }],
    };
    assert_eq!(
        compute_positive_inside_sign(&atoms, &residues, &alpha_pos),
        -1.0
    );
    let f_alpha_pos = extract_with(&alpha_pos);
    let b28 = 28 * STRUCT_3D_CHANNELS_V2;
    assert!(f_alpha_pos.struct_3d[b28 + 7] < 0.0);
    assert!(f_alpha_pos.struct_3d[b28 + 6] > 0.0 && f_alpha_pos.struct_3d[b28 + 6] <= 1.0);
    assert!((f_alpha_pos.struct_3d[b28 + 8] - 1.0_f32.tanh()).abs() < 1e-5);
    assert_eq!(f_alpha_pos.struct_3d[b28 + 9], 0.0);

    // 3. Flip normal -> -normal: sign flips to +1.0 and ch6/ch7 stay invariant.
    let mut alpha_neg = alpha_pos.clone();
    alpha_neg.normal = [0.0, 0.0, -1.0];
    assert_eq!(
        compute_positive_inside_sign(&atoms, &residues, &alpha_neg),
        1.0
    );
    let f_alpha_neg = extract_with(&alpha_neg);
    for i in 0..30 {
        let base = i * STRUCT_3D_CHANNELS_V2;
        assert!((f_alpha_pos.struct_3d[base + 6] - f_alpha_neg.struct_3d[base + 6]).abs() < 1e-6);
        assert!((f_alpha_pos.struct_3d[base + 7] - f_alpha_neg.struct_3d[base + 7]).abs() < 1e-6);
    }

    // 4. BetaOmp slab -> ch9 > 0, ch8 == 0; exact K+R tie -> +1.0.
    let mut beta_slab = alpha_pos.clone();
    beta_slab.class = MembraneSlabClass::BetaOmp;
    let f_beta = extract_with(&beta_slab);
    assert_eq!(f_beta.struct_3d[b28 + 8], 0.0);
    assert!((f_beta.struct_3d[b28 + 9] - 1.0_f32.tanh()).abs() < 1e-5);
    assert_eq!(
        compute_positive_inside_sign(&atoms, &[Residue::A; 30], &alpha_pos),
        1.0
    );
}

#[test]
fn test_has_gold269_cleavage_provenance_bit_and_kw1134_guard() {
    let dir = tempfile::tempdir().expect("tempdir");
    let pvtax = build_synthetic_tax(dir.path());
    let seq_gold_sp = make_seq("MKLLLLLLLLLLLLLAAAQEDKRST", 80);
    let seq_silv_sp = make_seq("MKVVVVVVVVVVVVVAAAQEDKRST", 80);
    let seq_uncert_sp = make_seq("MKIIIIIIIIIIIIIAAAQEDKRST", 80);
    let seq_kw1134 = make_seq("MKFFFFFFFFFFFFFAAAQEDKRST", 80);

    let (sprot_path, u30_path) = write_synthetic_vaults(
        dir.path(),
        &[
            ("G00001", &seq_gold_sp),
            ("G00002", &seq_silv_sp),
            ("G00003", &seq_uncert_sp),
            ("G00004", &seq_kw1134),
        ],
        &make_seq("MTTTTQQQQEEEERRRRDDDD", 84),
        &make_seq("MTTTTQQQQEEEERRRRDDDD", 83),
    );
    let p3d_path = dir.path().join("empty_g.p3d");
    let mut pw = StructureVaultWriter::new().with_spool_dir(dir.path());
    pw.add_chain(make_chain_input(
        "G00001",
        StructureSource::AfdbSwissProt,
        0,
        seq_gold_sp.clone(),
        Some(vec![90u8; seq_gold_sp.len()]),
    ))
    .expect("add afdb");
    pw.finish(&p3d_path).expect("finish");

    let sorting_tsv = dir.path().join("gold_cleav_sorting.tsv");
    fs::write(
        &sorting_tsv,
        "Entry\tEntry Name\tOrganism (ID)\tSignal peptide\tTransit peptide\tTransmembrane\tTopological domain\tIntramembrane\tLipidation\tSubcellular location [CC]\tKeywords\tPDB\tLength\n\
         G00001\tG1_HUMAN\t9606\tSIGNAL 1..18; /evidence=\"ECO:0000269\"\t\t\t\t\t\tSecreted\tSignal\t\t80\n\
         G00002\tG2_HUMAN\t9606\tSIGNAL 1..18; /evidence=\"ECO:0000305\"\t\t\t\t\t\tSecreted\tSignal\t\t80\n\
         G00003\tG3_HUMAN\t9606\tSIGNAL 1..?; /evidence=\"ECO:0000269\"\t\t\t\t\t\tSecreted\tSignal\t\t80\n",
    )
    .expect("write sorting");
    let supp_tsv = dir.path().join("supp_kw1134.tsv");
    fs::write(
        &supp_tsv,
        "Entry\tEntry Name\tOrganism (ID)\tSignal peptide\tTransit peptide\tTransmembrane\tTopological domain\tIntramembrane\tLipidation\tSubcellular location [CC]\tKeywords\tPDB\tLength\n\
         G00004\tG4_ECOLI\t562\tSIGNAL 1..18; /evidence=\"ECO:0000269\"\t\t\t\t\t\tCell outer membrane\tSignal;Transmembrane beta strand\t\t80\n",
    )
    .expect("write supp");
    let soluble_tsv = dir.path().join("empty_sol.tsv");
    fs::write(
        &soluble_tsv,
        "Entry\tEntry Name\tOrganism (ID)\tSubcellular location [CC]\tKeywords\tPDB\tLength\n",
    )
    .expect("write sol");

    let out_dir = dir.path().join("out_gold_cleav");
    let supps = [supp_tsv];
    let mut cfg = TopoExtractConfig::with_defaults(TopoExtractPaths {
        u30_vault: &u30_path,
        sprot_vault: &sprot_path,
        p3d_vault: &p3d_path,
        tax_pvtax: &pvtax,
        sorting_tm_tsv: &sorting_tsv,
        soluble_pe1_tsv: &soluble_tsv,
        exclude_tsvs: &[],
        exclude_fastas: &[],
        out_dir: &out_dir,
    });
    cfg.supplement_sorting_tsvs = &supps;
    cfg.msa_mode = MsaExtractMode::PrimaryCluster;
    cfg.shard_format = PvtshdFormatVersion::V3;

    let manifest = run_topo_extract_pipeline(&cfg).expect("run pipeline");
    // G00004 has KW-1134 (`Transmembrane beta strand`) with no FT TRANSMEM and no passing 3D slab:
    // MUST NOT be demoted into pure soluble Sec/SPI!
    assert_eq!(manifest.coverage.total_proteins, 3);
    assert_eq!(manifest.coverage.gold269_cleavage, 1);

    let bytes = fs::read(out_dir.join("shard_000.pvtshd")).expect("read shard");
    let view = PvtshdShardView::parse_and_validate(&bytes).expect("validate");
    assert_eq!(view.format, PvtshdFormatVersion::V3);
    for i in 0..view.records.len() {
        let acc = view.accession(i).expect("acc");
        let f = view.records[i].presence_flags;
        match acc {
            "G00001" => {
                assert_ne!(f & presence_flags::HAS_EXACT_CLEAVAGE, 0);
                assert_ne!(f & presence_flags::HAS_GOLD269_CLEAVAGE, 0);
            }
            "G00002" => {
                assert_ne!(f & presence_flags::HAS_EXACT_CLEAVAGE, 0);
                assert_eq!(f & presence_flags::HAS_GOLD269_CLEAVAGE, 0);
            }
            "G00003" => {
                assert_eq!(f & presence_flags::HAS_EXACT_CLEAVAGE, 0);
                assert_eq!(f & presence_flags::HAS_GOLD269_CLEAVAGE, 0);
            }
            other => panic!("unexpected accession {other}"),
        }
    }
}

fn place_beta_barrel_strand(
    raw: &[BackboneResidueAtoms],
    theta: f32,
    radius: f32,
    going_up: bool,
) -> Vec<BackboneResidueAtoms> {
    let p0 = raw[0].ca;
    let p1 = raw[raw.len() - 1].ca;
    let ax_raw = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let ax_len = (ax_raw[0] * ax_raw[0] + ax_raw[1] * ax_raw[1] + ax_raw[2] * ax_raw[2]).sqrt();
    let u_ax = [ax_raw[0] / ax_len, ax_raw[1] / ax_len, ax_raw[2] / ax_len];
    let mut sc_sum = [0.0_f32; 3];
    for (k, a) in raw.iter().enumerate() {
        if k % 2 == 0 {
            let d = [a.cb[0] - a.ca[0], a.cb[1] - a.ca[1], a.cb[2] - a.ca[2]];
            let proj = d[0] * u_ax[0] + d[1] * u_ax[1] + d[2] * u_ax[2];
            for c in 0..3 {
                sc_sum[c] += d[c] - proj * u_ax[c];
            }
        }
    }
    let sc_len = (sc_sum[0] * sc_sum[0] + sc_sum[1] * sc_sum[1] + sc_sum[2] * sc_sum[2]).sqrt();
    let u_out = [sc_sum[0] / sc_len, sc_sum[1] / sc_len, sc_sum[2] / sc_len];
    let u_tan = [
        u_ax[1] * u_out[2] - u_ax[2] * u_out[1],
        u_ax[2] * u_out[0] - u_ax[0] * u_out[2],
        u_ax[0] * u_out[1] - u_ax[1] * u_out[0],
    ];
    let mid = [
        f32::midpoint(p0[0], p1[0]),
        f32::midpoint(p0[1], p1[1]),
        f32::midpoint(p0[2], p1[2]),
    ];

    let t_out = [theta.cos(), theta.sin(), 0.0_f32];
    let t_ax = if going_up {
        [0.0_f32, 0.0, 1.0]
    } else {
        [0.0_f32, 0.0, -1.0]
    };
    let t_tan = [
        t_ax[1] * t_out[2] - t_ax[2] * t_out[1],
        t_ax[2] * t_out[0] - t_ax[0] * t_out[2],
        t_ax[0] * t_out[1] - t_ax[1] * t_out[0],
    ];
    let center = [radius * t_out[0], radius * t_out[1], 0.0_f32];
    let map_pt = |pt: [f32; 3]| -> [f32; 3] {
        let d = [pt[0] - mid[0], pt[1] - mid[1], pt[2] - mid[2]];
        let c_ax = d[0] * u_ax[0] + d[1] * u_ax[1] + d[2] * u_ax[2];
        let c_out = d[0] * u_out[0] + d[1] * u_out[1] + d[2] * u_out[2];
        let c_tan = d[0] * u_tan[0] + d[1] * u_tan[1] + d[2] * u_tan[2];
        [
            center[0] + c_ax * t_ax[0] + c_out * t_out[0] + c_tan * t_tan[0],
            center[1] + c_ax * t_ax[1] + c_out * t_out[1] + c_tan * t_tan[1],
            center[2] + c_ax * t_ax[2] + c_out * t_out[2] + c_tan * t_tan[2],
        ]
    };

    raw.iter()
        .map(|a| BackboneResidueAtoms {
            n: map_pt(a.n),
            ca: map_pt(a.ca),
            c: map_pt(a.c),
            o: map_pt(a.o),
            cb: map_pt(a.cb),
        })
        .collect()
}

/// Synthesizes a closed 8-stranded antiparallel inside-out β-barrel whose backbone N/CA/C/O atoms
/// satisfy Kabsch-Sander DSSP `SecondaryStructure::Sheet` after `AnchoredTorsionFrame` `NeRF`
/// round-tripping AND pass `detect_membrane_slab` as `MembraneSlabClass::BetaOmp`.
fn build_nerf_dssp_beta_barrel(
    n_term_leader_aa: usize,
) -> (Vec<Residue>, Vec<BackboneResidueAtoms>, Vec<u16>) {
    use core::f32::consts::PI;
    let n_strands = 8usize;
    let strand_len = 11usize;
    let phi_rad = -139.0_f32 * PI / 180.0;
    let psi_rad = 135.0_f32 * PI / 180.0;
    let radius = 6.3_f32;

    let mut strands: Vec<(Vec<Residue>, Vec<BackboneResidueAtoms>)> = Vec::with_capacity(n_strands);
    for s in 0..n_strands {
        let s_seq: Vec<Residue> = (0..strand_len)
            .map(|k| {
                if k % 2 == 0 {
                    if k == 0 || k == strand_len - 1 {
                        Residue::W
                    } else if k % 4 == 0 {
                        Residue::L
                    } else {
                        Residue::V
                    }
                } else if k % 3 == 0 {
                    Residue::D
                } else {
                    Residue::K
                }
            })
            .collect();
        let raw = synthesize_ideal_backbone(&s_seq, &vec![(phi_rad, psi_rad, PI); strand_len]);
        #[expect(
            clippy::cast_precision_loss,
            reason = "small strand index 0..8 fits in f32"
        )]
        let theta = (s as f32) * (2.0 * PI / (n_strands as f32));
        strands.push((
            s_seq,
            place_beta_barrel_strand(&raw, theta, radius, s % 2 == 0),
        ));
    }

    let mut seq = Vec::new();
    let mut atoms = Vec::new();
    let mut anchors = Vec::new();
    let s0_start = strands[0].1[0].ca;
    for i in 0..n_term_leader_aa {
        #[expect(
            clippy::cast_precision_loss,
            reason = "small synthetic leader index fits in f32"
        )]
        let dist_back = (n_term_leader_aa - i) as f32;
        seq.push(if i == 0 { Residue::M } else { Residue::A });
        let z = s0_start[2] - dist_back * 3.4;
        atoms.push(BackboneResidueAtoms {
            n: [s0_start[0], s0_start[1], z - 1.0],
            ca: [s0_start[0], s0_start[1], z],
            c: [s0_start[0], s0_start[1], z + 1.1],
            o: [s0_start[0] + 1.0, s0_start[1], z + 1.1],
            cb: [s0_start[0] - 1.0, s0_start[1], z],
        });
    }

    for s in 0..n_strands {
        anchors.push(u16::try_from(seq.len()).expect("anchor"));
        let end_ca = strands[s].1[strand_len - 1].ca;
        let next_ca = strands[(s + 1) % n_strands].1[0].ca;
        seq.extend_from_slice(&strands[s].0);
        atoms.extend_from_slice(&strands[s].1);
        let dz = if s % 2 == 0 { 2.4_f32 } else { -2.4_f32 };
        anchors.push(u16::try_from(seq.len()).expect("loop anchor"));
        for t in [0.33_f32, 0.67_f32] {
            let ca = [
                end_ca[0] + t * (next_ca[0] - end_ca[0]),
                end_ca[1] + t * (next_ca[1] - end_ca[1]),
                end_ca[2] + t * (next_ca[2] - end_ca[2]) + dz,
            ];
            let dir = [
                (next_ca[0] - end_ca[0]) * 0.15,
                (next_ca[1] - end_ca[1]) * 0.15,
            ];
            seq.push(Residue::G);
            atoms.push(BackboneResidueAtoms {
                n: [ca[0] - dir[0], ca[1] - dir[1], ca[2]],
                ca,
                c: [ca[0] + dir[0], ca[1] + dir[1], ca[2]],
                o: [ca[0] + dir[0], ca[1] + dir[1], ca[2] + 1.0],
                cb: ca,
            });
        }
    }
    (seq, atoms, anchors)
}

struct BetaChainSpec<'a> {
    acc: &'a str,
    sec_acc: Option<&'a str>,
    source: StructureSource,
    span_start: u16,
    seq: Vec<Residue>,
    atoms: &'a [BackboneResidueAtoms],
    anchors: &'a [u16],
    plddt: Option<Vec<u8>>,
}

fn make_beta_barrel_chain_input(spec: BetaChainSpec<'_>) -> P3dChainInput {
    let len_u16 = u16::try_from(spec.seq.len()).expect("len");
    let mut state0_frame = AnchoredTorsionFrame::from_cartesian_with_gaps_and_anchors(
        &spec.seq,
        spec.atoms,
        None,
        &[],
        spec.anchors,
    )
    .expect("frame");
    if let Some(q) = spec.plddt {
        state0_frame.quality_q = q;
    }
    let states_3di = extract_3di_sequence(spec.atoms);
    let resolution = if spec.source.is_experimental() {
        ExperimentalResolution::from_angstroms(2.0)
    } else {
        None
    };
    P3dChainInput {
        accession: spec.acc.to_owned(),
        secondary_accession: spec.sec_acc.map(str::to_owned),
        description: format!("{} synthetic beta barrel", spec.acc),
        tax_id: TaxId::new(562),
        span: CanonicalSpan0::from_raw(spec.span_start, len_u16).expect("span"),
        source: spec.source,
        resolution,
        col0_quality_q: if spec.source.is_experimental() {
            40
        } else {
            92
        },
        col1_worst_quality_q: if spec.source.is_experimental() {
            20
        } else {
            88
        },
        residues: spec.seq,
        states_3di,
        state0_frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    }
}

struct BetaMiningFixture {
    u30_path: PathBuf,
    sprot_path: PathBuf,
    p3d_path: PathBuf,
    pvtax: PathBuf,
    sorting_tsv: PathBuf,
    soluble_tsv: PathBuf,
    exc_fasta: PathBuf,
}

fn write_beta_mining_vaults(
    dir: &Path,
    singletons: &[(&str, &[Residue])],
    seq_oracle_p3d: &[Residue],
    seq_p3d_sib: &[Residue],
    seq_tsv_sib: &[Residue],
) -> (PathBuf, PathBuf) {
    let sprot_path = dir.join("beta_sprot.pvault");
    let u30_path = dir.join("beta_u30.pvault");
    let mut sw = VaultWriter::new(TopologyMode::Monolithic);
    let mut uw = VaultWriter::new(TopologyMode::Monolithic);

    let add_singleton = |w: &mut VaultWriter, acc: &str, seq: &[Residue], prefix: &str| {
        let len_u16 = u16::try_from(seq.len()).expect("len");
        w.add_cluster(IngestCluster {
            family_accession: String::new(),
            family_id_name: String::new(),
            centroid: seq.to_vec(),
            col_entropy_bins: vec![EntropyBin::from_u2(0); seq.len()],
            members: vec![IngestMember::centroid(
                format!("{prefix}{acc}"),
                format!("{acc} desc"),
                TaxId::new(562),
                len_u16,
            )],
        })
        .expect("add singleton");
    };
    for &(acc, seq) in singletons {
        add_singleton(&mut sw, acc, seq, "");
        add_singleton(&mut uw, acc, seq, "UniRef100_");
    }

    let oracle_len_u16 = u16::try_from(seq_oracle_p3d.len()).expect("len");
    let sibp_delta = SequenceDelta {
        start_pos: 0,
        ops: vec![
            DeltaOp::Match {
                len: std::num::NonZeroU16::new(1).expect("1"),
            },
            DeltaOp::Delete {
                len: std::num::NonZeroU16::new(1).expect("1"),
            },
            DeltaOp::Insert {
                residues: vec![Residue::F],
            },
            DeltaOp::Match {
                len: std::num::NonZeroU16::new(oracle_len_u16 - 2).expect("rest"),
            },
        ],
    };
    let sibt_delta = SequenceDelta {
        start_pos: 0,
        ops: vec![DeltaOp::Match {
            len: std::num::NonZeroU16::new(u16::try_from(seq_tsv_sib.len()).expect("tsv len"))
                .expect("nz"),
        }],
    };
    uw.add_cluster(IngestCluster {
        family_accession: String::new(),
        family_id_name: String::new(),
        centroid: seq_oracle_p3d.to_vec(),
        col_entropy_bins: vec![EntropyBin::from_u2(0); seq_oracle_p3d.len()],
        members: vec![
            IngestMember::centroid(
                "UniRef100_Q9ORA1".to_owned(),
                "oracle p3d".to_owned(),
                TaxId::new(562),
                oracle_len_u16,
            ),
            IngestMember::aligned_member(
                "UniRef100_Q9SIBP".to_owned(),
                "p3d sib".to_owned(),
                TaxId::new(562),
                u16::try_from(seq_p3d_sib.len()).expect("sibp len"),
                99,
                100,
                sibp_delta,
            ),
            IngestMember::aligned_member(
                "UniRef100_Q9SIBT".to_owned(),
                "tsv sib".to_owned(),
                TaxId::new(562),
                u16::try_from(seq_tsv_sib.len()).expect("sibt len"),
                80,
                80,
                sibt_delta,
            ),
        ],
    })
    .expect("add shared oracle cluster");
    add_singleton(&mut sw, "Q9ORA1", seq_oracle_p3d, "");
    add_singleton(&mut sw, "Q9SIBP", seq_p3d_sib, "");
    add_singleton(&mut sw, "Q9SIBT", seq_tsv_sib, "");
    sw.finish(&sprot_path).expect("finish sw");
    uw.finish(&u30_path).expect("finish uw");
    (sprot_path, u30_path)
}

fn write_beta_mining_tsvs(dir: &Path, seq_oracle_p3d: &[Residue]) -> (PathBuf, PathBuf, PathBuf) {
    let exc_fasta = dir.join("custom_oracle.fasta");
    fs::write(
        &exc_fasta,
        format!(
            ">CUSTOM_ORACLE_ONLY_HASH\n{}\n",
            seq_to_string(seq_oracle_p3d)
        ),
    )
    .expect("write exc fasta");
    let sorting_tsv = dir.join("beta_sorting.tsv");
    fs::write(
        &sorting_tsv,
        "Entry\tEntry Name\tOrganism (ID)\tSignal peptide\tTransit peptide\tTransmembrane\tTopological domain\tIntramembrane\tLipidation\tSubcellular location [CC]\tKeywords\tPDB\tLength\n\
         Q9SIBT\tSIBT_ECOLI\t562\tSIGNAL 1..18; /evidence=\"ECO:0000269\"\t\t\t\t\t\tPeriplasm\tSignal\t\t80\n",
    )
    .expect("write sorting");
    let soluble_tsv = dir.join("beta_soluble.tsv");
    fs::write(
        &soluble_tsv,
        "Entry\tEntry Name\tOrganism (ID)\tSubcellular location [CC]\tKeywords\tPDB\tLength\n",
    )
    .expect("write soluble");
    (sorting_tsv, soluble_tsv, exc_fasta)
}

fn build_beta_mining_fixture(dir: &Path) -> BetaMiningFixture {
    let pvtax = build_synthetic_tax(dir);
    let (mut seq_afdb_beta, atoms_afdb, anc_afdb) = build_nerf_dssp_beta_barrel(20);
    seq_afdb_beta[0] = Residue::M;
    let mut seq_oracle_p3d = deterministic_pseudo_seq(42_000, seq_afdb_beta.len());
    seq_oracle_p3d[0] = Residue::M;
    seq_oracle_p3d[1] = Residue::Y;
    let mut seq_p3d_sib = seq_oracle_p3d.clone();
    seq_p3d_sib[1] = Residue::F;
    let seq_tsv_sib = make_seq("MKLLLLLLLLLLLLLAAAQEDKRST", 80);

    let (mut seq_pdb_beta, atoms_pdb, anc_pdb) = build_nerf_dssp_beta_barrel(0);
    seq_pdb_beta[0] = Residue::W;
    let mut seq_pdb_precursor = make_seq("MKLLLLLLLLLAAAA", 15);
    seq_pdb_precursor.extend_from_slice(&seq_pdb_beta);
    let mut seq_giant_precursor = make_seq("MKGGGGGGGGGG", 120);
    seq_giant_precursor.extend_from_slice(&seq_pdb_beta);

    let (sprot_path, u30_path) = write_beta_mining_vaults(
        dir,
        &[
            ("O10001", seq_afdb_beta.as_slice()),
            ("O10002", seq_pdb_precursor.as_slice()),
            ("O_GIANT", seq_giant_precursor.as_slice()),
        ],
        &seq_oracle_p3d,
        &seq_p3d_sib,
        &seq_tsv_sib,
    );

    let p3d_path = dir.join("beta_mining.p3d");
    let mut pw = StructureVaultWriter::new().with_spool_dir(dir);
    for (acc, seq) in [
        ("O10001", seq_afdb_beta),
        ("Q9ORA1", seq_oracle_p3d.clone()),
        ("Q9SIBP", seq_p3d_sib),
    ] {
        let plddt = Some(vec![92u8; seq.len()]);
        pw.add_chain(make_beta_barrel_chain_input(BetaChainSpec {
            acc,
            sec_acc: None,
            source: StructureSource::AfdbSwissProt,
            span_start: 0,
            seq,
            atoms: &atoms_afdb,
            anchors: &anc_afdb,
            plddt,
        }))
        .expect("add afdb");
    }
    for (acc, sec, start) in [("9OMP_A", "O10002", 15u16), ("9GNT_A", "O_GIANT", 120)] {
        pw.add_chain(make_beta_barrel_chain_input(BetaChainSpec {
            acc,
            sec_acc: Some(sec),
            source: StructureSource::WwPdb,
            span_start: start,
            seq: seq_pdb_beta.clone(),
            atoms: &atoms_pdb,
            anchors: &anc_pdb,
            plddt: None,
        }))
        .expect("add pdb");
    }
    pw.finish(&p3d_path).expect("finish p3d");
    let (sorting_tsv, soluble_tsv, exc_fasta) = write_beta_mining_tsvs(dir, &seq_oracle_p3d);

    BetaMiningFixture {
        u30_path,
        sprot_path,
        p3d_path,
        pvtax,
        sorting_tsv,
        soluble_tsv,
        exc_fasta,
    }
}

#[test]
fn test_p3d_direct_beta_omp_mining_transitive_seqhash_closure_and_max_len_gate() {
    let dir = tempfile::tempdir().expect("tempdir");
    let fx = build_beta_mining_fixture(dir.path());
    let out_dir = dir.path().join("out_beta_mining");
    let exc_fastas = [fx.exc_fasta];
    let mut cfg = TopoExtractConfig::with_defaults(TopoExtractPaths {
        u30_vault: &fx.u30_path,
        sprot_vault: &fx.sprot_path,
        p3d_vault: &fx.p3d_path,
        tax_pvtax: &fx.pvtax,
        sorting_tm_tsv: &fx.sorting_tsv,
        soluble_pe1_tsv: &fx.soluble_tsv,
        exclude_tsvs: &[],
        exclude_fastas: &exc_fastas,
        out_dir: &out_dir,
    });
    cfg.msa_mode = MsaExtractMode::PrimaryCluster;
    cfg.shard_format = PvtshdFormatVersion::V2;
    cfg.evidence_policy = EvidenceAdmissionPolicy::LegacyV2;
    cfg.silver_slab_policy = SilverSlabPolicy::EnabledLegacy;
    cfg.scan_p3d_beta_omp = true;
    cfg.max_seq_len = 160;

    let manifest = run_topo_extract_pipeline(&cfg).expect("run p3d beta mining");
    assert!(manifest.quarantine.post_build_verification.is_zero());
    assert_eq!(manifest.coverage.pdb_3d_feature_count, 0);
    assert_eq!(manifest.coverage.afdb_nterm_truncated_count, 0);
    assert_eq!(manifest.skipped.skipped_too_long, 1);
    let scan = manifest.p3d_beta_scan.as_ref().expect("p3d_beta_scan");
    assert_eq!(scan.closure_stems_harvested, 1);
    assert_eq!(manifest.coverage.total_proteins, 2);
    assert_eq!(manifest.coverage.p3d_direct_beta_omp_admitted, 2);
    assert_eq!(
        manifest.quarantine.dropped_by_acc
            + manifest.quarantine.dropped_by_seq_hash
            + manifest.quarantine.dropped_by_u30_cluster
            + manifest.quarantine.dropped_by_sprot_cluster,
        manifest.skipped.skipped_quarantined
    );

    let shard_bytes = fs::read(out_dir.join("shard_000.pvtshd")).expect("read shard");
    let view = PvtshdShardView::parse_and_validate(&shard_bytes).expect("validate v2");
    let accs: Vec<&str> = (0..view.records.len())
        .filter_map(|i| view.accession(i))
        .collect();
    assert_eq!(accs, vec!["O10001", "O10002"]);

    // O10001 (AFDB β-OMP): HAS_3D_FEATURES + HAS_AFDB_SLAB_LABEL + ch9 > 0 + ch8 == 0 + N-term SEC_SPI marginalized!
    let r0 = view.records[0];
    assert_eq!(r0.primary_class, TopoProteinClass::BetaOmp as u8);
    assert_eq!(r0.label_tier, LabelSourceTier::SilverSlab3d as u8);
    assert_ne!(r0.presence_flags & presence_flags::HAS_3D_FEATURES, 0);
    assert_ne!(r0.presence_flags & presence_flags::HAS_AFDB_SLAB_LABEL, 0);
    let o0 = usize::try_from(r0.res_offset).expect("off");
    assert_ne!(view.label_mask_u16[o0] & crf_state::SEC_SPI, 0);
    assert_eq!(view.struct_3d_f32[o0 * STRUCT_3D_CHANNELS_V2 + 8], 0.0);
    assert!(view.struct_3d_f32[o0 * STRUCT_3D_CHANNELS_V2 + 9] > 0.0);

    // O10002 (PDB100-only β-OMP): HAS_PDB_SLAB_LABEL, ZERO 3D input features!
    let r1 = view.records[1];
    assert_eq!(r1.primary_class, TopoProteinClass::BetaOmp as u8);
    assert_eq!(r1.label_tier, LabelSourceTier::SilverSlab3d as u8);
    assert_eq!(r1.presence_flags & presence_flags::HAS_3D_FEATURES, 0);
    assert_ne!(r1.presence_flags & presence_flags::HAS_PDB_SLAB_LABEL, 0);
    let o1 = usize::try_from(r1.res_offset).expect("off");
    let l1 = usize::from(r1.seq_len);
    assert!(
        view.col_flags_u8[o1..o1 + l1]
            .iter()
            .all(|&f| (f & col_flags::HAS_3D_COL) == 0)
    );
    assert!(
        view.struct_3d_f32[o1 * STRUCT_3D_CHANNELS_V2..(o1 + l1) * STRUCT_3D_CHANNELS_V2]
            .iter()
            .all(|&v| v == 0.0)
    );
}

#[test]
fn test_strict_unannotated_beta_barrel_gate_rejects_pt_barrel_and_admits_multidomain_omp() {
    let slab = MembraneSlabResult {
        class: MembraneSlabClass::BetaOmp,
        normal: [0.0, 0.0, 1.0],
        z_center_a: 0.0,
        half_thickness_a: 12.0,
        slab_orientation_score: 55.0,
        spans: vec![],
    };
    let mk_atom = |z: f32| BackboneResidueAtoms {
        n: [0.0, 0.0, z - 0.5],
        ca: [0.0, 0.0, z],
        c: [0.0, 0.0, z + 0.5],
        o: [0.8, 0.0, z + 0.5],
        cb: [1.0, 0.0, z],
    };
    // 1. Multi-domain OMP (BamA-like): 10 Sheet residues inside |z|<=12, 20 Helix residues outside |z|=25.
    let mut atoms_omp = vec![mk_atom(0.0); 10];
    atoms_omp.extend(vec![mk_atom(25.0); 20]);
    let mut dssp_omp = vec![SecondaryStructure::Sheet; 10];
    dssp_omp.extend(vec![SecondaryStructure::Helix; 20]);
    let (h_omp, e_omp) = compute_in_slab_ss_fractions(&atoms_omp, &dssp_omp, &slab);
    assert_eq!(h_omp, 0.0);
    assert_eq!(e_omp, 1.0);

    // 2. Soluble αββα PT-barrel (FolE2/ABBA-prenyltransferase-like): 6 Sheet + 4 Helix inside |z|<=12.
    let atoms_pt = vec![mk_atom(0.0); 10];
    let mut dssp_pt = vec![SecondaryStructure::Sheet; 6];
    dssp_pt.extend(vec![SecondaryStructure::Helix; 4]);
    let (h_pt, e_pt) = compute_in_slab_ss_fractions(&atoms_pt, &dssp_pt, &slab);
    assert!((h_pt - 0.4).abs() < 1e-6);
    assert!((e_pt - 0.6).abs() < 1e-6);

    let spans_8: Vec<Span1Based> = (0..8u16)
        .map(|k| Span1Based {
            start_1based: 1 + k * 12,
            end_1based: 10 + k * 12,
        })
        .collect();
    let base_proj = |h_f: f32, e_f: f32| ProjectedChainSlab {
        chain_id: pvault_core::types::P3dChainId::new(0).expect("cid"),
        source: SlabSourceKind::Afdb,
        class: MembraneSlabClass::BetaOmp,
        slab_orientation_score: 55.0,
        half_thickness_a: 12.0,
        mean_plddt: Some(90),
        spans: spans_8.clone(),
        slab_observed: vec![true; 100],
        slab_observed_count: 100,
        modeled_target_residues: 100,
        in_slab_helix_frac: h_f,
        in_slab_sheet_frac: e_f,
    };
    assert!(passes_strict_unannotated_beta_barrel_gate(&base_proj(
        h_omp, e_omp
    )));
    assert!(!passes_strict_unannotated_beta_barrel_gate(&base_proj(
        h_pt, e_pt
    )));
}

fn deterministic_pseudo_seq(seed: u64, len: usize) -> Vec<Residue> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let idx = usize::try_from((state >> 32) % 20).expect("aa20");
        out.push(Residue::ALL[idx]);
    }
    out
}

fn mutate_with_exact_identity(
    src: &[Residue],
    keep_num: usize,
    keep_den: usize,
    seed: u64,
) -> Vec<Residue> {
    let mut state = seed.wrapping_add(0xA5A5_5A5A);
    let mut out = Vec::with_capacity(src.len());
    for (i, &r) in src.iter().enumerate() {
        if (i * keep_num) % keep_den < keep_num {
            out.push(r);
        } else {
            // Substitute with a distinct amino acid (preferring conservative swaps so BLOSUM62 >= 20).
            state = state
                .wrapping_mul(2_862_933_555_777_941_757)
                .wrapping_add(1);
            let cur = r.as_usize();
            let alt = (cur + 1 + usize::try_from((state >> 32) % 3).expect("alt")) % 20;
            out.push(Residue::ALL[alt]);
        }
    }
    out
}

fn conservative_non_identical_sub(r: Residue) -> Residue {
    match r {
        Residue::L | Residue::V => Residue::I,
        Residue::I | Residue::M => Residue::L,
        Residue::F | Residue::W => Residue::Y,
        Residue::Y => Residue::F,
        Residue::D => Residue::E,
        Residue::E => Residue::D,
        Residue::K => Residue::R,
        Residue::R => Residue::K,
        Residue::N | Residue::H => Residue::Q,
        Residue::Q => Residue::N,
        Residue::S => Residue::T,
        Residue::T | Residue::A | Residue::C => Residue::S,
        _ => Residue::A,
    }
}

fn distinct_murphy10_sub(r: Residue) -> Residue {
    match r {
        Residue::A => Residue::S,
        Residue::S | Residue::T => Residue::N,
        Residue::E | Residue::D | Residue::N | Residue::Q => Residue::K,
        Residue::K | Residue::R | Residue::H => Residue::Q,
        Residue::F | Residue::Y | Residue::W => Residue::H,
        _ => Residue::A,
    }
}

#[test]
fn test_axis5_local_homolog_quarantine_35_80_96pct_adversarial_and_nterm() {
    let oracle_full = deterministic_pseudo_seq(101, 120);
    // Hydrophobic TM-helix-rich oracle (diverse L/I/V/M/F/A/G/W/Y transmembrane core).
    let oracle_tm: Vec<Residue> = "MKKDPQRAVLIFMVGAIWLYVFMAILGSKRDTNEQAVLIMFVWGYILMAVFGSRKDPQEN"
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    // Signal-peptide oracle for N-terminal 70-aa check.
    let oracle_sp = deterministic_pseudo_seq(303, 180);

    let mut q = QuarantineIndex::default();
    q.add_oracle_sequence(&oracle_full)
        .expect("add oracle_full");
    q.add_oracle_sequence(&oracle_tm).expect("add oracle_tm");
    q.add_oracle_sequence(&oracle_sp).expect("add oracle_sp");
    q.build_homolog_index().expect("build homolog index");
    assert_eq!(q.oracle_seq_count(), 3);

    let mut scratch = LocalHomologScratch::default();

    // 1. 95.9%-ID paralog (OmpA-like, 5 substitutions in 120 aa), different acc/hash/cluster.
    let mut hom_96 = oracle_full.clone();
    for pos in [10, 35, 60, 85, 110] {
        hom_96[pos] = Residue::ALL[(hom_96[pos].as_usize() + 1) % 20];
    }
    assert_eq!(
        q.check_candidate_with_seq("NEW96", 1, Some(9991), Some(9992), &hom_96, &mut scratch),
        Some(QuarantineHitReason::LocalHomolog30Pct),
        "95.9%-ID paralog must be rejected by Axis 5"
    );

    // 2. 80%-ID fragment (60 aa embedded inside unrelated flanking domains).
    let mut hom_80 = deterministic_pseudo_seq(701, 40);
    hom_80.extend(mutate_with_exact_identity(&oracle_full[20..80], 4, 5, 17));
    hom_80.extend(deterministic_pseudo_seq(702, 40));
    assert_eq!(
        q.check_candidate_with_seq("NEW80", 2, Some(9993), Some(9994), &hom_80, &mut scratch),
        Some(QuarantineHitReason::LocalHomolog30Pct),
        "80%-ID local fragment must be rejected by Axis 5"
    );

    // 3. 35%-ID homolog over 60 aa (>=50% shorter-chain coverage; distinct acc/hash/cluster).
    let mut hom_35 = deterministic_pseudo_seq(801, 20);
    for (i, &r) in oracle_full[10..70].iter().enumerate() {
        hom_35.push(if i % 20 < 7 {
            r
        } else {
            conservative_non_identical_sub(r)
        });
    }
    hom_35.extend(deterministic_pseudo_seq(802, 20));
    assert_eq!(
        q.check_candidate_with_seq("NEW35", 3, Some(9995), Some(9996), &hom_35, &mut scratch),
        Some(QuarantineHitReason::LocalHomolog30Pct),
        "35%-ID homolog must be rejected by Axis 5"
    );

    // 4. Adversarial period-3 (33.3%-ID) 54-aa homolog (>=50% shorter-chain coverage) with ZERO
    // exact 4-mers (`1111`/`11011`/`1010101`) and ZERO contiguous Murphy-10 6-mers (caught by `1001001001`).
    let mut hom_per3 = deterministic_pseudo_seq(901, 15);
    for (i, &r) in oracle_full[20..74].iter().enumerate() {
        hom_per3.push(if i % 3 == 0 {
            r
        } else {
            distinct_murphy10_sub(r)
        });
    }
    hom_per3.extend(deterministic_pseudo_seq(902, 15));
    assert_eq!(
        q.check_candidate_with_seq("ADVPER3", 4, None, None, &hom_per3, &mut scratch),
        Some(QuarantineHitReason::LocalHomolog30Pct),
        "Adversarial period-3 (33.3%-ID, zero contiguous 4-mers) homolog must be rejected"
    );

    // 5. Hydrophobic TM-helix homolog (50% ID across 60 aa TM segment).
    let hom_tm = mutate_with_exact_identity(&oracle_tm, 1, 2, 42);
    assert_eq!(
        q.check_candidate_with_seq("NEWTM", 5, None, None, &hom_tm, &mut scratch),
        Some(QuarantineHitReason::LocalHomolog30Pct),
        "Hydrophobic TM-helix homolog must be rejected by Axis 5"
    );

    // 6. N-terminal 70-aa SP/TM1 homolog (50%-ID in first 35 aa, completely unrelated C-term 35..200).
    let mut hom_nterm = mutate_with_exact_identity(&oracle_sp[..40], 1, 2, 99);
    hom_nterm.extend(deterministic_pseudo_seq(950, 160));
    assert_eq!(
        q.check_candidate_with_seq("NEWNTERM", 6, None, None, &hom_nterm, &mut scratch),
        Some(QuarantineHitReason::LocalHomolog30Pct),
        "N-terminal 70-aa SP/TM1 homolog must be rejected by Axis 5"
    );

    // 7. Unrelated control (including unrelated poly-Leu SP h-region) must NOT be rejected.
    let mut unrelated = "MKLLLLLLLLLLLAAGA"
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect::<Vec<_>>();
    unrelated.extend(deterministic_pseudo_seq(123_456, 140));
    assert_eq!(
        q.check_candidate_with_seq("UNREL1", 7, None, None, &unrelated, &mut scratch),
        None,
        "Unrelated sequence with generic poly-Leu SP must not trigger false Axis-5 rejection"
    );
}

#[test]
fn test_axis5_staged_shard_verifier_fails_closed_on_local_homolog_leak() {
    let oracle_full = deterministic_pseudo_seq(101, 120);
    let mut q = QuarantineIndex::default();
    q.add_oracle_sequence(&oracle_full)
        .expect("add oracle_full");
    q.build_homolog_index().expect("build homolog index");

    let mut hom_96 = oracle_full.clone();
    for pos in [10, 35, 60, 85, 110] {
        hom_96[pos] = Residue::ALL[(hom_96[pos].as_usize() + 1) % 20];
    }

    // verify_staged_shards_zero_leakage MUST fail closed when a staged shard leaks a >=30%-ID homolog!
    let dir = tempfile::tempdir().expect("tempdir");
    let mut staging = StagedShardSet::new(dir.path()).expect("staging");
    let mut builder = PvtshdShardBuilder::new(0);
    let leaked_aa: Vec<u8> = hom_96
        .iter()
        .map(|r| u8::try_from(r.as_usize().min(20)).expect("aa"))
        .collect();
    let len = leaked_aa.len();
    let item = ExtractedProteinItem {
        accession: "LEAK96".to_owned(),
        record: RawTopoRecord {
            seq_hash64: 0xDEAD_BEEF,
            cluster_id: 88_888,
            sprot_cluster_id: 88_889,
            tax_id: 9606,
            msa_depth: 1,
            n_eff: 1.0,
            slab_orientation_score: 0.0,
            seq_len: u16::try_from(len).expect("len"),
            primary_class: TopoProteinClass::Globular as u8,
            label_tier: LabelSourceTier::Gold269 as u8,
            coarse_tax: CoarseTaxonomy::Euk as u8,
            afdb_mean_plddt: 255,
            lineage_tax6: LineageTax6::EukNonPlastid as u8,
            v5_supervision_flags:
                pvault_topo_train::types::v5_supervision_flags::HAS_TOPOLOGY_CRF_LABEL,
            ..RawTopoRecord::default()
        },
        aa_u8: leaked_aa,
        label_mask_u16: vec![crf_state::INSIDE; len],
        col_flags_u8: vec![0u8; len],
        msa_profile_f32: vec![0.0f32; len * MSA_PROFILE_CHANNELS],
        struct_3d_f32: vec![0.0f32; len * STRUCT_3D_CHANNELS],
    };
    builder.push(&item).expect("push leaked");
    let (tmp_path, final_name) = staging.register_shard(0);
    builder
        .write_staged_file(&tmp_path, final_name)
        .expect("write staged");
    let err = verify_staged_shards_zero_leakage(&staging.staged_paths(), &q)
        .expect_err("staged verifier must fail closed on Axis-5 local homolog leak");
    assert!(
        err.to_string().contains("local_homolog_30pct=1"),
        "error message must report Axis-5 count: {err}"
    );
}

fn non_conservative_blosum_sub(res: Residue) -> Residue {
    // Maps each AA to a genuinely non-conservative BLOSUM62 mismatch (-2 to -3),
    // modeling real divergent 30%-35%-ID homologs without artificially inflated positive scores.
    match res {
        Residue::A | Residue::G | Residue::S | Residue::T | Residue::P => Residue::W,
        Residue::D | Residue::E | Residue::N | Residue::Q => Residue::I,
        Residue::K | Residue::R | Residue::H => Residue::F,
        _ => Residue::D,
    }
}

fn realistic_mixed_sub(res: Residue, idx: usize) -> Residue {
    // Mixes mildly negative/neutral BLOSUM62 mismatches (1/3) with genuinely non-conservative
    // mismatches (2/3, -2..-3) so 33%-35%-ID homologs have realistic low ungapped scores in [18, 32].
    if idx.is_multiple_of(3) {
        match res {
            Residue::A | Residue::S => Residue::T,
            Residue::T | Residue::N | Residue::Q | Residue::H => Residue::S,
            Residue::K | Residue::R => Residue::E,
            Residue::D | Residue::E => Residue::K,
            Residue::F | Residue::Y | Residue::W => Residue::L,
            Residue::M | Residue::C => Residue::V,
            _ => Residue::A,
        }
    } else {
        non_conservative_blosum_sub(res)
    }
}

fn assert_staged_shard_fails_axis5(q: &QuarantineIndex, accession: &str, leaked_seq: &[Residue]) {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut staging = StagedShardSet::new(dir.path()).expect("staging");
    let mut builder = PvtshdShardBuilder::new(0);
    let leaked_aa: Vec<u8> = leaked_seq
        .iter()
        .map(|r| u8::try_from(r.as_usize().min(20)).expect("aa"))
        .collect();
    let len = leaked_aa.len();
    let item = ExtractedProteinItem {
        accession: accession.to_owned(),
        record: RawTopoRecord {
            seq_hash64: 0xCAFE_BABE,
            cluster_id: 99_991,
            sprot_cluster_id: 99_992,
            tax_id: 9606,
            msa_depth: 1,
            n_eff: 1.0,
            slab_orientation_score: 0.0,
            seq_len: u16::try_from(len).expect("len"),
            primary_class: TopoProteinClass::Globular as u8,
            label_tier: LabelSourceTier::Gold269 as u8,
            coarse_tax: CoarseTaxonomy::Euk as u8,
            afdb_mean_plddt: 255,
            lineage_tax6: LineageTax6::EukNonPlastid as u8,
            v5_supervision_flags:
                pvault_topo_train::types::v5_supervision_flags::HAS_TOPOLOGY_CRF_LABEL,
            ..RawTopoRecord::default()
        },
        aa_u8: leaked_aa,
        label_mask_u16: vec![crf_state::INSIDE; len],
        col_flags_u8: vec![0u8; len],
        msa_profile_f32: vec![0.0f32; len * MSA_PROFILE_CHANNELS],
        struct_3d_f32: vec![0.0f32; len * STRUCT_3D_CHANNELS],
    };
    builder.push(&item).expect("push leaked");
    let (tmp_path, final_name) = staging.register_shard(0);
    builder
        .write_staged_file(&tmp_path, final_name)
        .expect("write staged");
    let err = verify_staged_shards_zero_leakage(&staging.staged_paths(), q)
        .expect_err("staged verifier must fail closed on Axis-5 local homolog leak");
    assert!(
        err.to_string().contains("local_homolog_30pct=1"),
        "error message must report Axis-5 count: {err}"
    );
}

#[test]
fn test_axis5_gapped_and_realistic_low_score_full_chain_homologs() {
    use pvault_core::blosum::BLOSUM62_SCORES;

    let oracle = deterministic_pseudo_seq(777, 140);
    let mut q = QuarantineIndex::default();
    q.add_oracle_sequence(&oracle).expect("add oracle");
    q.build_homolog_index().expect("build homolog index");
    let mut scratch = LocalHomologScratch::default();

    // 1. Gapped 35%-ID 46-aa homolog: two 22-aa blocks separated by a 2-aa insertion,
    //    with realistic mixed mismatches (each block has 8/22 matches, ungapped score ~20-27).
    let mut block1 = oracle[20..42].to_vec();
    let mut block2 = oracle[42..64].to_vec();
    for (i, r) in block1.iter_mut().enumerate() {
        if !matches!(i, 0 | 2 | 4 | 6 | 12 | 14 | 16 | 18) {
            *r = realistic_mixed_sub(*r, i);
        }
    }
    for (i, r) in block2.iter_mut().enumerate() {
        if !matches!(i, 1 | 3 | 5 | 7 | 13 | 15 | 17 | 19) {
            *r = realistic_mixed_sub(*r, i + 1);
        }
    }
    let b1_score: i32 = oracle[20..42]
        .iter()
        .zip(&block1)
        .map(|(a, b)| i32::from(BLOSUM62_SCORES[a.as_usize()][b.as_usize()]))
        .sum();
    let b2_score: i32 = oracle[42..64]
        .iter()
        .zip(&block2)
        .map(|(a, b)| i32::from(BLOSUM62_SCORES[a.as_usize()][b.as_usize()]))
        .sum();
    assert!(
        (16..=32).contains(&b1_score) && (16..=32).contains(&b2_score),
        "test fixture blocks must have realistic low ungapped scores (got b1={b1_score}, b2={b2_score})"
    );
    let mut gapped_35 = deterministic_pseudo_seq(8_101, 15);
    gapped_35.extend_from_slice(&block1);
    gapped_35.push(Residue::G);
    gapped_35.push(Residue::G);
    gapped_35.extend_from_slice(&block2);
    gapped_35.extend(deterministic_pseudo_seq(8_102, 15));
    assert_eq!(
        q.check_candidate_with_seq("GAP35", 701, None, None, &gapped_35, &mut scratch),
        Some(QuarantineHitReason::LocalHomolog30Pct),
        "gapped 35%-ID 46-aa homolog (>=50% shorter-chain coverage, E<=1e-3) must be rejected by Axis 5"
    );
    assert_staged_shard_fails_axis5(&q, "LEAK_GAP35", &gapped_35);

    // 2. Ungapped 33.3%-ID 70-aa homolog (>=50% shorter-chain coverage, Karlin-Altschul E <= 1e-3)
    //    must be rejected by Axis 5.
    let mut ungapped_seg = oracle[40..110].to_vec();
    for (i, r) in ungapped_seg.iter_mut().enumerate() {
        if i % 3 != 0 {
            *r = if i % 2 == 0 {
                conservative_non_identical_sub(*r)
            } else {
                realistic_mixed_sub(*r, i)
            };
        }
    }
    let mut ungapped_33 = deterministic_pseudo_seq(8_201, 15);
    ungapped_33.extend_from_slice(&ungapped_seg);
    ungapped_33.extend(deterministic_pseudo_seq(8_202, 15));
    assert_eq!(
        q.check_candidate_with_seq("UNGAP33", 702, None, None, &ungapped_33, &mut scratch),
        Some(QuarantineHitReason::LocalHomolog30Pct),
        "ungapped E<=1e-3 35%-ID 70-aa homolog (>=50% coverage) must be rejected by Axis 5"
    );

    // 3. Guard against false-positive drops: a short 42-aa non-significant (E >> 1e-3) low-score
    //    segment embedded in a long unrelated chain (<50% coverage) must NOT be rejected.
    let mut noise_seg = oracle[70..112].to_vec();
    for (i, r) in noise_seg.iter_mut().enumerate() {
        if i % 3 != 0 {
            *r = non_conservative_blosum_sub(*r);
        }
    }
    let noise_score: i32 = oracle[70..112]
        .iter()
        .zip(&noise_seg)
        .map(|(a, b)| i32::from(BLOSUM62_SCORES[a.as_usize()][b.as_usize()]))
        .sum();
    assert!(
        noise_score <= 36,
        "noise fixture must have non-significant score <= 36 (got {noise_score})"
    );
    let mut unrelated_long = deterministic_pseudo_seq(8_301, 120);
    unrelated_long.extend_from_slice(&noise_seg);
    unrelated_long.extend(deterministic_pseudo_seq(8_302, 120));
    assert_eq!(
        q.check_candidate_with_seq("NOISE42", 703, None, None, &unrelated_long, &mut scratch),
        None,
        "sub-significance random 42-aa alignment inside long chain must not falsely drop training proteins"
    );
}

#[test]
fn test_axis5_nterm_35pct_no_4mer_and_decoy_diag_homolog() {
    let oracle = deterministic_pseudo_seq(777, 140);
    let mut q = QuarantineIndex::default();
    q.add_oracle_sequence(&oracle).expect("add oracle");
    q.build_homolog_index().expect("build homolog index");
    let mut scratch = LocalHomologScratch::default();

    // N-terminal 70-aa 34.3%-ID SP/TM1 homolog with NO contiguous 4-mer, realistic mixed mismatches,
    // and an unrelated decoy 3-mer at the tail of the 70-aa window (different diagonal).
    let mut nterm_70 = oracle[..70].to_vec();
    for (i, r) in nterm_70.iter_mut().enumerate() {
        let keep = matches!(
            i,
            0 | 2
                | 4
                | 6
                | 8
                | 10
                | 14
                | 16
                | 18
                | 22
                | 24
                | 26
                | 30
                | 32
                | 34
                | 38
                | 40
                | 42
                | 46
                | 48
                | 50
                | 54
                | 56
                | 58
        );
        if !keep {
            *r = realistic_mixed_sub(*r, i);
        }
    }
    nterm_70[64..67].copy_from_slice(&oracle[10..13]);
    let mut nterm_cand = nterm_70;
    nterm_cand.extend(deterministic_pseudo_seq(8_301, 60));
    assert_eq!(
        q.check_candidate_with_seq("NTERM35", 703, None, None, &nterm_cand, &mut scratch),
        Some(QuarantineHitReason::LocalHomolog30Pct),
        "35%-ID N-term 70-aa homolog without contiguous 4-mers must be rejected by Axis 5"
    );
}

#[test]
fn test_axis5_worst_case_tm_sp_resource_envelope_bound() {
    // 500 unrelated hydrophobic TM/SP-enriched oracles (realistic hydrophobic-enriched SP + TM composition).
    let tm_aa: Vec<Residue> = "LLIIVVAFFMGSTYWCPQ"
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let mk_sp_tm = |seed: u64| -> Vec<Residue> {
        let mut s = seed.wrapping_add(0x517C_C1B7_2722_0A95);
        let mut next_u64 = || {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            s
        };
        let mut seq = Vec::with_capacity(126);
        seq.push(Residue::M);
        seq.push(if next_u64().is_multiple_of(2) {
            Residue::K
        } else {
            Residue::R
        });
        // 14-aa hydrophobic-enriched SP h-region
        for _ in 0..14 {
            let idx = usize::try_from((next_u64() >> 32) % (tm_aa.len() as u64)).expect("sp");
            seq.push(tm_aa[idx]);
        }
        seq.extend(deterministic_pseudo_seq(10_000 + seed, 44));
        // 22-aa hydrophobic-enriched TM helix core
        for _ in 0..22 {
            let idx = usize::try_from((next_u64() >> 32) % (tm_aa.len() as u64)).expect("tm");
            seq.push(tm_aa[idx]);
        }
        seq.extend(deterministic_pseudo_seq(20_000 + seed, 44));
        seq
    };

    let mut q = QuarantineIndex::default();
    let mut embedded_tm = Vec::new();
    for i in 0..500u64 {
        let seq = mk_sp_tm(i);
        if i == 250 {
            embedded_tm = seq.clone();
        }
        q.add_oracle_sequence(&seq).expect("add tm oracle");
    }
    q.build_homolog_index().expect("build tm index");

    let mut scratch = LocalHomologScratch::default();
    // Unrelated hydrophobic SP + TM query must NOT trigger quadratic SW blowup or false-positive.
    let query_unrelated = mk_sp_tm(999_999);
    let matched_unrel = q.check_local_homolog(&query_unrelated, &mut scratch);
    assert!(
        !matched_unrel,
        "unrelated SP/TM query falsely matched! sw_calls={}, postings={}",
        scratch.last_sw_calls, scratch.last_postings_visited
    );
    assert!(
        scratch.last_full_sw_calls < 200 && scratch.last_nterm_sw_calls < 200,
        "unrelated SP/TM query must stay bounded (full_sw={}, nterm_sw={}, total_sw={}, postings={})",
        scratch.last_full_sw_calls,
        scratch.last_nterm_sw_calls,
        scratch.last_sw_calls,
        scratch.last_postings_visited
    );
    assert!(
        scratch.last_postings_visited < 10_000,
        "unrelated SP/TM query postings must remain sub-linear (postings={})",
        scratch.last_postings_visited
    );

    // Embedded 50%-ID hydrophobic TM-helix homolog of oracle #250 must still be caught cleanly.
    let hom_250 = mutate_with_exact_identity(&embedded_tm, 1, 2, 77);
    assert!(
        q.check_local_homolog(&hom_250, &mut scratch),
        "true hydrophobic TM homolog inside TM/SP-enriched corpus must be rejected"
    );

    // Embedded 33.3%-ID period-3 homolog (>=50% shorter-chain coverage, E<=1e-3) of oracle #250
    // inside TM/SP-enriched corpus must also be caught cleanly via the `1001001001` shape.
    let mut hom_per3 = deterministic_pseudo_seq(555_001, 15);
    for (i, &r) in embedded_tm[15..85].iter().enumerate() {
        hom_per3.push(if i % 3 == 0 {
            r
        } else {
            conservative_non_identical_sub(r)
        });
    }
    hom_per3.extend(deterministic_pseudo_seq(555_002, 15));
    assert!(
        q.check_local_homolog(&hom_per3, &mut scratch),
        "embedded 33.3%-ID periodic homolog inside TM/SP-enriched corpus must be rejected"
    );
}

#[test]
fn test_silver_slab_partial_non_tm_masking_and_gold_strictness() {
    // 1. SilverSlab3d AlphaTM: detected TM [30..50) stays ALPHA_TM_MASK; collar [28..30) and [50..52)
    // stays ALPHA_LOOP_MASK; >=3 aa away [0..28) and [52..100) widens to ALPHA_WILDCARD_MASK (no BetaOmp).
    let obs = vec![true; 100];
    let alpha_res = build_crf_label_masks(&CrfMaskBuildSpec {
        seq_len: 100,
        primary_class: TopoProteinClass::AlphaTm,
        coarse_tax: CoarseTaxonomy::Euk,
        verified_sorting: None,
        has_rule_only_sorting: false,
        tm_spans: &[Span1Based {
            start_1based: 31,
            end_1based: 50,
        }],
        topo_doms: &[],
        intramems: &[],
        slab_observed: Some(&obs),
        silver_slab_non_tm_policy: SilverSlabNonTmPolicy::DEFAULT_V3,
        protected_loop_positions_1based: &[],
        min_tm_duration_aa: 10,
    })
    .expect("SilverSlab3d AlphaTM v3 mask");
    assert!(verify_label_mask_satisfiable_with_min_tm_duration(
        &alpha_res.label_masks,
        10
    ));
    assert_eq!(alpha_res.label_masks[10], crf_state::ALPHA_WILDCARD_MASK);
    assert_eq!(alpha_res.label_masks[27], crf_state::ALPHA_WILDCARD_MASK);
    assert_eq!(alpha_res.label_masks[28], crf_state::ALPHA_LOOP_MASK);
    assert_eq!(alpha_res.label_masks[29], crf_state::ALPHA_LOOP_MASK);
    assert_eq!(alpha_res.label_masks[30], crf_state::ALPHA_TM_MASK);
    assert_eq!(alpha_res.label_masks[49], crf_state::ALPHA_TM_MASK);
    assert_eq!(alpha_res.label_masks[50], crf_state::ALPHA_LOOP_MASK);
    assert_eq!(alpha_res.label_masks[51], crf_state::ALPHA_LOOP_MASK);
    assert_eq!(alpha_res.label_masks[52], crf_state::ALPHA_WILDCARD_MASK);
    assert!(
        alpha_res
            .label_masks
            .iter()
            .all(|&m| (m & crf_state::OMP_WILDCARD_MASK) == 0),
        "AlphaTM partial mask must never leak BetaOmp bits"
    );

    // 2. SilverSlab3d BetaOMP: barrel domain [25..80) widens unannotated non-strand >=3 aa from strands
    // to OMP_WILDCARD_MASK, while soluble domains outside barrel ([0..25) and [80..100)) stay OMP_LOOP_MASK!
    let beta_res = build_crf_label_masks(&CrfMaskBuildSpec {
        seq_len: 100,
        primary_class: TopoProteinClass::BetaOmp,
        coarse_tax: CoarseTaxonomy::Bac,
        verified_sorting: None,
        has_rule_only_sorting: false,
        tm_spans: &[
            Span1Based {
                start_1based: 26,
                end_1based: 35,
            },
            Span1Based {
                start_1based: 71,
                end_1based: 80,
            },
        ],
        topo_doms: &[],
        intramems: &[],
        slab_observed: Some(&obs),
        silver_slab_non_tm_policy: SilverSlabNonTmPolicy::DEFAULT_V3,
        protected_loop_positions_1based: &[],
        min_tm_duration_aa: 10,
    })
    .expect("SilverSlab3d BetaOMP v3 mask");
    assert_eq!(beta_res.label_masks[5], crf_state::OMP_LOOP_MASK);
    assert_eq!(beta_res.label_masks[35], crf_state::OMP_LOOP_MASK);
    assert_eq!(beta_res.label_masks[36], crf_state::OMP_LOOP_MASK);
    assert_eq!(beta_res.label_masks[37], crf_state::OMP_WILDCARD_MASK);
    assert_eq!(beta_res.label_masks[67], crf_state::OMP_WILDCARD_MASK);
    assert_eq!(beta_res.label_masks[68], crf_state::OMP_LOOP_MASK);
    assert_eq!(beta_res.label_masks[69], crf_state::OMP_LOOP_MASK);
    assert_eq!(beta_res.label_masks[90], crf_state::OMP_LOOP_MASK);
    assert!(
        beta_res
            .label_masks
            .iter()
            .all(|&m| (m & crf_state::ALPHA_WILDCARD_MASK) == 0),
        "BetaOMP partial mask must never leak AlphaTM bits"
    );

    // 3. Gold269 / SilverNonRule (slab_observed: None, StrictLoop): ZERO widening!
    let gold_res = build_crf_label_masks(&CrfMaskBuildSpec {
        seq_len: 100,
        primary_class: TopoProteinClass::AlphaTm,
        coarse_tax: CoarseTaxonomy::Euk,
        verified_sorting: None,
        has_rule_only_sorting: false,
        tm_spans: &[Span1Based {
            start_1based: 31,
            end_1based: 50,
        }],
        topo_doms: &[],
        intramems: &[],
        slab_observed: None,
        silver_slab_non_tm_policy: SilverSlabNonTmPolicy::StrictLoop,
        protected_loop_positions_1based: &[],
        min_tm_duration_aa: 10,
    })
    .expect("Gold269 AlphaTM strict mask");
    assert_eq!(gold_res.label_masks[10], crf_state::ALPHA_LOOP_MASK);
    assert_eq!(gold_res.label_masks[75], crf_state::ALPHA_LOOP_MASK);
}

#[test]
fn test_crf_duration_10_satisfiability_and_relaxation_edge_cases() {
    let mk_spec = |seq_len: usize,
                   tm_spans: &'static [Span1Based],
                   topo_doms: &'static [ParsedTopoDomFt]| CrfMaskBuildSpec {
        seq_len,
        primary_class: TopoProteinClass::AlphaTm,
        coarse_tax: CoarseTaxonomy::Euk,
        verified_sorting: None,
        has_rule_only_sorting: false,
        tm_spans,
        topo_doms,
        intramems: &[],
        slab_observed: None,
        silver_slab_non_tm_policy: SilverSlabNonTmPolicy::StrictLoop,
        protected_loop_positions_1based: &[],
        min_tm_duration_aa: 10,
    };

    // 1. Interior short 6-aa TM span under D=10 relaxes asymmetrically to satisfiable.
    let short_int = build_crf_label_masks(&mk_spec(
        50,
        &[Span1Based {
            start_1based: 20,
            end_1based: 25,
        }],
        &[],
    ))
    .expect("interior <10 aa AlphaTM span must relax cleanly under D=10");
    assert!(verify_label_mask_satisfiable_with_min_tm_duration(
        &short_int.label_masks,
        10
    ));

    // 2. Boundary-clipped 6-aa TM span at start=1 (shifts full deficit rightward!).
    let clipped_start = build_crf_label_masks(&mk_spec(
        30,
        &[Span1Based {
            start_1based: 1,
            end_1based: 6,
        }],
        &[],
    ))
    .expect("start-clipped <10 aa AlphaTM span must relax cleanly under D=10");
    assert!(verify_label_mask_satisfiable_with_min_tm_duration(
        &clipped_start.label_masks,
        10
    ));

    // 3. 0-gap adjacent 10 aa + 10 aa AlphaTM junction under D=10 relaxes cleanly!
    let adj_10_10 = build_crf_label_masks(&mk_spec(
        60,
        &[
            Span1Based {
                start_1based: 15,
                end_1based: 24,
            },
            Span1Based {
                start_1based: 25,
                end_1based: 34,
            },
        ],
        &[
            ParsedTopoDomFt {
                start_1based: 1,
                end_1based: 14,
                side: TopoDomSide::Inside,
                evidence: FtEvidenceTier::Gold269,
            },
            ParsedTopoDomFt {
                start_1based: 35,
                end_1based: 60,
                side: TopoDomSide::Inside,
                evidence: FtEvidenceTier::Gold269,
            },
        ],
    ))
    .expect("0-gap 10+10 AlphaTM junction must relax cleanly under D=10");
    assert!(verify_label_mask_satisfiable_with_min_tm_duration(
        &adj_10_10.label_masks,
        10
    ));

    // 4. L < D (8 aa AlphaTM chain under D=10) fails closed with None.
    assert!(
        build_crf_label_masks(&mk_spec(
            8,
            &[Span1Based {
                start_1based: 1,
                end_1based: 8,
            }],
            &[],
        ))
        .is_none(),
        "AlphaTM chain shorter than D=10 must fail closed"
    );
}

#[test]
fn test_pvtshd03_layout_col_flags_state3di_lineage_tax6_and_fail_closed_validation() {
    assert_eq!(core::mem::size_of::<RawTopoRecord>(), 64);
    assert_eq!(core::mem::offset_of!(RawTopoRecord, lineage_tax6), 55);
    assert_eq!(core::mem::offset_of!(RawTopoRecord, loc10_mask), 56);
    assert_eq!(core::mem::offset_of!(RawTopoRecord, mem_assoc4_mask), 58);
    assert_eq!(
        core::mem::offset_of!(RawTopoRecord, v5_supervision_flags),
        59
    );
    assert_eq!(core::mem::offset_of!(RawTopoRecord, reserved_v4), 60);
    assert_eq!(STRUCT_3D_CHANNELS_V3, 6);
    assert_eq!(
        PvtshdFormatVersion::from_header_tuple(PVTSHD_V3_MAGIC, 3, 6),
        Some(PvtshdFormatVersion::V3)
    );
    assert_eq!(
        PvtshdFormatVersion::from_header_tuple(PVTSHD_V3_MAGIC, 3, 10),
        None
    );

    // Pack & unpack col_flags_u8 for all 20 State3Di states + Unknown + absent 3D.
    for (idx, &st) in State3Di::ALL.iter().enumerate() {
        let packed = col_flags::pack_v3(true, true, Some(st));
        assert!(col_flags::is_valid_v3(packed));
        let unpacked = col_flags::unpack_state_3di_plus1(packed);
        if idx < 20 {
            assert_eq!(usize::from(unpacked), idx + 1);
        } else {
            assert_eq!(unpacked, 0);
        }
    }
    assert_eq!(
        col_flags::unpack_state_3di_plus1(col_flags::pack_v3(true, false, Some(State3Di::S5))),
        0
    );
    // Bit 7 set -> fail-closed.
    assert!(!col_flags::is_valid_v3(col_flags::RESERVED_BIT7_MASK));
    // state_3di_plus1 == 21 -> fail-closed.
    assert!(!col_flags::is_valid_v3(
        col_flags::HAS_3D_COL | (21u8 << col_flags::STATE_3DI_SHIFT)
    ));
    // Non-zero state_3di_plus1 without HAS_3D_COL -> fail-closed.
    assert!(!col_flags::is_valid_v3(1u8 << col_flags::STATE_3DI_SHIFT));
}

#[test]
fn test_pvtshd03_roundtrip_and_fail_closed_bit7_and_tax6_mismatch() {
    // Roundtrip a valid PVTSHD03 shard and verify fail-closed corruption detection.
    let dir = tempfile::tempdir().expect("tempdir");
    let mut builder = PvtshdShardBuilder::new_with_version(0, PvtshdFormatVersion::V3);
    let len = 24usize;
    let mut flags_vec = vec![col_flags::pack_v3(true, true, Some(State3Di::S19)); len];
    flags_vec[0] = col_flags::pack_v3(true, true, Some(State3Di::S0));
    flags_vec[len - 1] = col_flags::pack_v3(false, true, Some(State3Di::Unknown));
    let item = ExtractedProteinItem {
        accession: "M00001".to_owned(),
        record: RawTopoRecord {
            res_offset: 0,
            seq_hash64: 0xABCD_1234,
            cluster_id: 10,
            sprot_cluster_id: 20,
            tax_id: 3702,
            msa_depth: 4,
            n_eff: 3.5,
            slab_orientation_score: 0.0,
            seq_len: u16::try_from(len).expect("len"),
            cleavage_pos: 0,
            presence_flags: presence_flags::HAS_ALPHA_TM
                | presence_flags::HAS_MEMPROTMD_LABEL
                | presence_flags::HAS_3D_FEATURES,
            tm_span_count: 1,
            primary_class: TopoProteinClass::AlphaTm as u8,
            label_tier: LabelSourceTier::GoldMemProtMd as u8,
            coarse_tax: CoarseTaxonomy::Euk as u8,
            cv_fold: 2,
            afdb_mean_plddt: 91,
            slab_source: SlabSourceKind::None as u8,
            cluster_source: 1,
            lineage_tax6: LineageTax6::EukPlastid as u8,
            loc10_mask: 0,
            mem_assoc4_mask: 0,
            v5_supervision_flags: 0,
            reserved_v4: [0u8; 4],
        },
        aa_u8: vec![0u8; len],
        label_mask_u16: vec![crf_state::INSIDE; len],
        col_flags_u8: flags_vec,
        msa_profile_f32: vec![0.0f32; len * MSA_PROFILE_CHANNELS],
        struct_3d_f32: vec![0.0f32; len * STRUCT_3D_CHANNELS_V3],
    };
    builder.push(&item).expect("push v3");
    let p = dir.path().join("v3.pvtshd");
    builder
        .write_staged_file(&p, "shard_000.pvtshd".to_owned())
        .expect("write v3");
    let raw = fs::read(&p).expect("read v3");
    let view = PvtshdShardView::parse_and_validate(&raw).expect("parse v3");
    assert_eq!(view.format, PvtshdFormatVersion::V3);
    assert_eq!(
        view.records[0].label_tier,
        LabelSourceTier::GoldMemProtMd as u8
    );
    assert_eq!(view.records[0].lineage_tax6, LineageTax6::EukPlastid as u8);
    assert_ne!(
        view.records[0].presence_flags & presence_flags::HAS_MEMPROTMD_LABEL,
        0
    );
    assert_eq!(col_flags::unpack_state_3di_plus1(view.col_flags_u8[0]), 1);
    assert_eq!(col_flags::unpack_state_3di_plus1(view.col_flags_u8[1]), 20);
    assert_eq!(
        col_flags::unpack_state_3di_plus1(view.col_flags_u8[len - 1]),
        0
    );

    // Inject invalid bit-7 in col_flags_u8 and verify parse_and_validate fails closed.
    let mut bad_item = item.clone();
    bad_item.col_flags_u8[0] |= col_flags::RESERVED_BIT7_MASK;
    let mut bad_b = PvtshdShardBuilder::new_with_version(0, PvtshdFormatVersion::V3);
    bad_b.push(&bad_item).expect("push bad bit7");
    let p_bad = dir.path().join("v3_bad_bit7.pvtshd");
    bad_b
        .write_staged_file(&p_bad, "bad.pvtshd".to_owned())
        .expect("write bad bit7");
    assert!(PvtshdShardView::parse_and_validate(&fs::read(&p_bad).expect("read")).is_err());

    // Inject inconsistent coarse_tax vs lineage_tax6 -> fails closed.
    let mut bad_tax = item;
    bad_tax.record.lineage_tax6 = LineageTax6::BacGramPos as u8; // coarse_tax is Euk!
    let mut bad_b2 = PvtshdShardBuilder::new_with_version(0, PvtshdFormatVersion::V3);
    bad_b2.push(&bad_tax).expect("push bad tax");
    let p_bad2 = dir.path().join("v3_bad_tax.pvtshd");
    bad_b2
        .write_staged_file(&p_bad2, "bad2.pvtshd".to_owned())
        .expect("write bad tax");
    assert!(PvtshdShardView::parse_and_validate(&fs::read(&p_bad2).expect("read")).is_err());
}

#[test]
fn test_lineage_tax6_biological_taxonomy_all_seven_species_and_unmapped() {
    let dir = tempfile::tempdir().expect("tempdir");
    // Build a realistic NCBI taxonomy tree covering all 7 required species & clades:
    // human (9606), yeast (559292), Arabidopsis (3702), E. coli (83333),
    // B. subtilis (224308), M. tuberculosis (1773), M. jannaschii (243232).
    let nodes_dmp = "\
1\t|\t1\t|\tno rank\t|\n\
2759\t|\t1\t|\tsuperkingdom\t|\n\
2\t|\t1\t|\tsuperkingdom\t|\n\
2157\t|\t1\t|\tsuperkingdom\t|\n\
33090\t|\t2759\t|\tkingdom\t|\n\
3702\t|\t33090\t|\tspecies\t|\n\
9606\t|\t2759\t|\tspecies\t|\n\
4932\t|\t2759\t|\tspecies\t|\n\
559292\t|\t4932\t|\tstrain\t|\n\
1224\t|\t2\t|\tphylum\t|\n\
562\t|\t1224\t|\tspecies\t|\n\
83333\t|\t562\t|\tstrain\t|\n\
1239\t|\t2\t|\tphylum\t|\n\
1423\t|\t1239\t|\tspecies\t|\n\
224308\t|\t1423\t|\tstrain\t|\n\
201174\t|\t2\t|\tphylum\t|\n\
1773\t|\t201174\t|\tspecies\t|\n\
243232\t|\t2157\t|\tstrain\t|\n";
    let names_dmp = "\
1\t|\troot\t|\t\t|\tscientific name\t|\n\
2759\t|\tEukaryota\t|\t\t|\tscientific name\t|\n\
2\t|\tBacteria\t|\t\t|\tscientific name\t|\n\
2157\t|\tArchaea\t|\t\t|\tscientific name\t|\n\
33090\t|\tViridiplantae\t|\t\t|\tscientific name\t|\n\
3702\t|\tArabidopsis thaliana\t|\t\t|\tscientific name\t|\n\
9606\t|\tHomo sapiens\t|\t\t|\tscientific name\t|\n\
4932\t|\tSaccharomyces cerevisiae\t|\t\t|\tscientific name\t|\n\
559292\t|\tSaccharomyces cerevisiae S288C\t|\t\t|\tscientific name\t|\n\
1224\t|\tPseudomonadota\t|\t\t|\tscientific name\t|\n\
562\t|\tEscherichia coli\t|\t\t|\tscientific name\t|\n\
83333\t|\tEscherichia coli K-12\t|\t\t|\tscientific name\t|\n\
1239\t|\tBacillota\t|\t\t|\tscientific name\t|\n\
1423\t|\tBacillus subtilis\t|\t\t|\tscientific name\t|\n\
224308\t|\tBacillus subtilis subsp. subtilis str. 168\t|\t\t|\tscientific name\t|\n\
201174\t|\tActinomycetota\t|\t\t|\tscientific name\t|\n\
1773\t|\tMycobacterium tuberculosis\t|\t\t|\tscientific name\t|\n\
243232\t|\tMethanocaldococcus jannaschii DSM 2661\t|\t\t|\tscientific name\t|\n";
    let td = dir.path().join("taxdump_lineage6");
    fs::create_dir_all(&td).expect("mkdir taxdump");
    fs::write(td.join("nodes.dmp"), nodes_dmp).expect("nodes.dmp");
    fs::write(td.join("names.dmp"), names_dmp).expect("names.dmp");
    let pvtax_path = dir.path().join("lineage6.pvtax");
    let src = TaxonomyInputSource::detect(&td).expect("detect tax");
    TaxPvtaxBuilder::build_to_file(&src, &pvtax_path, "2026_01").expect("build pvtax");
    let view = TaxPvtaxView::open(&pvtax_path, IntegrityPolicy::HeaderOnlyFastOpen).expect("open");
    let resolver = LineageTax6Resolver::from_tax_view(&view);

    assert_eq!(resolver.resolve(&view, 9_606), LineageTax6::EukNonPlastid);
    assert_eq!(resolver.resolve(&view, 559_292), LineageTax6::EukNonPlastid);
    assert_eq!(resolver.resolve(&view, 3_702), LineageTax6::EukPlastid);
    assert_eq!(resolver.resolve(&view, 83_333), LineageTax6::BacGramNeg);
    assert_eq!(resolver.resolve(&view, 224_308), LineageTax6::BacGramPos);
    assert_eq!(resolver.resolve(&view, 1_773), LineageTax6::BacGramPos);
    assert_eq!(resolver.resolve(&view, 243_232), LineageTax6::Arc);
    assert_eq!(resolver.resolve(&view, 0), LineageTax6::Unknown);
    assert_eq!(resolver.resolve(&view, 999_999_999), LineageTax6::Unknown);
}

#[test]
fn test_nonseg_quarantine_multidomain_bucket_overflow_and_hydrophobic_sp() {
    // 1. Multidomain loophole closed: 60-aa 65%-ID domain shared between a 700-aa oracle and an
    //    800-aa candidate (< 10% shorter-chain coverage, well below legacy 50% cutoff) MUST be caught!
    let shared_domain = deterministic_pseudo_seq(42_001, 60);
    let mut oracle_long = deterministic_pseudo_seq(42_002, 320);
    oracle_long.extend_from_slice(&shared_domain);
    oracle_long.extend(deterministic_pseudo_seq(42_003, 320));

    let mut cand_long = deterministic_pseudo_seq(42_004, 370);
    cand_long.extend(mutate_with_exact_identity(&shared_domain, 13, 20, 7));
    cand_long.extend(deterministic_pseudo_seq(42_005, 370));

    let mut q = QuarantineIndex::default();
    q.add_oracle_sequence(&oracle_long)
        .expect("add long oracle");
    q.build_homolog_index().expect("build");
    let mut scratch = LocalHomologScratch::default();
    assert!(
        q.check_local_homolog(&cand_long, &mut scratch),
        "multidomain 65%-ID 60-aa domain inside 800-aa chain must be quarantined (no 50% cov loophole)"
    );
    assert!(
        q.check_local_homolog_exhaustive(&cand_long, &mut scratch),
        "exhaustive SIMD SW must also catch multidomain homolog"
    );

    // 2. Bucket overflow (> 4,096 postings) closed: add 4,200 decoy oracles sharing `ACDE` +
    //    one true homolog AFTER posting #4,096; must still be caught!
    let mut q_big = QuarantineIndex::default();
    for i in 0..4_200u64 {
        let mut s: Vec<Residue> = b"ACDE"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        s.extend(deterministic_pseudo_seq(50_000 + i, 56));
        q_big.add_oracle_sequence(&s).expect("add decoy");
    }
    let mut target_tail: Vec<Residue> = b"ACDE"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    target_tail.extend(deterministic_pseudo_seq(99_999, 60));
    q_big.add_oracle_sequence(&target_tail).expect("add tail");
    q_big.build_homolog_index().expect("build big");

    let mut query_tail = target_tail.clone();
    // Mutate positions outside the shared 4-mer to 55% ID
    for i in (4..query_tail.len()).step_by(2) {
        query_tail[i] = conservative_non_identical_sub(query_tail[i]);
    }
    assert!(
        q_big.check_local_homolog(&query_tail, &mut scratch),
        "homolog placed past posting #4,096 in a saturated 4-mer bucket must NOT escape"
    );

    // 3. Hydrophobic low-complexity TM/SP stretch (previously masked by SEG-20) must be caught!
    let hydro_oracle: Vec<Residue> = "MKKLLVLLVLLVLLVLLVLLVLLVLLVLLVLLVLLVAAGQEDKRSWPYHTNMCIFLVALI"
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let mut q_hydro = QuarantineIndex::default();
    q_hydro
        .add_oracle_sequence(&hydro_oracle)
        .expect("add hydro");
    q_hydro.build_homolog_index().expect("build hydro");
    assert!(
        q_hydro.check_local_homolog(&hydro_oracle, &mut scratch),
        "non-SEG quarantine must catch low-entropy hydrophobic SP/TM stretch"
    );
}

#[test]
fn test_pairwise_sw_cv_symmetric_permutation_invariance_and_fail_closed_verifier() {
    let base = deterministic_pseudo_seq(70_001, 100);
    // Pair A (len 100) and B (len 160): distinct clusters/hashes, share 45%-ID over 60 aa.
    let mut seq_b = deterministic_pseudo_seq(70_002, 50);
    seq_b.extend(mutate_with_exact_identity(&base[20..80], 9, 20, 3));
    seq_b.extend(deterministic_pseudo_seq(70_003, 50));
    // Chain C (len 130): shares 45%-ID with B's tail (transitive A ~ B ~ C).
    let mut seq_c = deterministic_pseudo_seq(70_004, 70);
    seq_c.extend(mutate_with_exact_identity(&seq_b[100..160], 9, 20, 5));
    // Unrelated D (len 110).
    let seq_d = deterministic_pseudo_seq(70_005, 110);

    let cands_fwd = [
        PairwiseFoldCandidate {
            key: FoldCandidateKey {
                cluster_key: CanonicalClusterKey::UniRef30(1),
                u30_cid: Some(1),
                sprot_cid: None,
                seq_hash64: 101,
                primary_class: TopoProteinClass::AlphaTm,
                label_tier: LabelSourceTier::GoldMemProtMd,
                has_topology_crf_label: true,
                loc10_mask: 0,
            },
            accession: "PA",
            seq: &base,
        },
        PairwiseFoldCandidate {
            key: FoldCandidateKey {
                cluster_key: CanonicalClusterKey::UniRef30(2),
                u30_cid: Some(2),
                sprot_cid: None,
                seq_hash64: 102,
                primary_class: TopoProteinClass::AlphaTm,
                label_tier: LabelSourceTier::GoldMemProtMd,
                has_topology_crf_label: true,
                loc10_mask: 0,
            },
            accession: "PB",
            seq: &seq_b,
        },
        PairwiseFoldCandidate {
            key: FoldCandidateKey {
                cluster_key: CanonicalClusterKey::UniRef30(3),
                u30_cid: Some(3),
                sprot_cid: None,
                seq_hash64: 103,
                primary_class: TopoProteinClass::AlphaTm,
                label_tier: LabelSourceTier::GoldMemProtMd,
                has_topology_crf_label: true,
                loc10_mask: 0,
            },
            accession: "PC",
            seq: &seq_c,
        },
        PairwiseFoldCandidate {
            key: FoldCandidateKey {
                cluster_key: CanonicalClusterKey::UniRef30(4),
                u30_cid: Some(4),
                sprot_cid: None,
                seq_hash64: 104,
                primary_class: TopoProteinClass::AlphaTm,
                label_tier: LabelSourceTier::GoldMemProtMd,
                has_topology_crf_label: true,
                loc10_mask: 0,
            },
            accession: "PD",
            seq: &seq_d,
        },
    ];

    let (folds_fwd, edges_fwd) = assign_pairwise_sw_stratified_folds(&cands_fwd);
    assert!(edges_fwd >= 2, "must unite transitive SW edges A~B~C");
    assert_eq!(folds_fwd[0], folds_fwd[1]);
    assert_eq!(folds_fwd[1], folds_fwd[2]);

    // Reverse input permutation -> identical fold assignment per accession (permutation invariance)!
    let cands_rev = [cands_fwd[3], cands_fwd[2], cands_fwd[1], cands_fwd[0]];
    let (folds_rev, edges_rev) = assign_pairwise_sw_stratified_folds(&cands_rev);
    assert_eq!(edges_fwd, edges_rev);
    assert_eq!(folds_fwd[0], folds_rev[3]);
    assert_eq!(folds_fwd[1], folds_rev[2]);
    assert_eq!(folds_fwd[2], folds_rev[1]);
    assert_eq!(folds_fwd[3], folds_rev[0]);

    let receipt = verify_cross_fold_zero_leakage(&cands_fwd, &folds_fwd, edges_fwd, true)
        .expect("clean cross-fold verification");
    assert!(receipt.is_zero());
    assert!(receipt.exhaustive_sw_verified);

    // Forged fold assignment separating PA and PB MUST fail closed!
    let mut forged = folds_fwd;
    forged[1] = (forged[0] + 1) % 5;
    let err = verify_cross_fold_zero_leakage(&cands_fwd, &forged, edges_fwd, true)
        .expect_err("forged cross-fold SW leak must fail closed");
    assert!(err.to_string().contains("full_sw_pairs="));
}

#[test]
fn test_memprotmd_spdx_allowlist_whole_chain_multi_pdb_and_nag_parity() {
    let dir = tempfile::tempdir().expect("tempdir");

    // 1. Fail-closed SPDX allowlist rejection (`CC-BY-NC-4.0` forbidden).
    let bad_mpm = dir.path().join("bad_mpm.tsv");
    fs::write(
        &bad_mpm,
        "accession\ttax_id\tpdb_id\tchain_id\tresolution\ttm_class\tspans\tspan_directions\tmodeled_intervals\tspdx_license\tsequence\n\
         P11111\t9606\t1abc\tA\t2.0\talpha\t30..50\t1\t1..100\tCC-BY-NC-4.0\t\n",
    )
    .expect("write bad mpm");
    assert!(
        parse_memprotmd_tsv(&bad_mpm).is_err(),
        "non-commercial SPDX license must fail closed"
    );

    let bad_nag = dir.path().join("bad_nag.tsv");
    fs::write(
        &bad_nag,
        "accession\tpdb_id\tchain_id\tpos_1based\tspdx_license\n\
         P11111\t1abc\tA\t15\tOPM-ACADEMIC\n",
    )
    .expect("write bad nag");
    assert!(
        parse_nag_anchors_tsv(&bad_nag).is_err(),
        "non-allowlisted NAG SPDX license must fail closed"
    );

    // 2. Whole-chain atomicity: non-alternating directions & out-of-bounds spans rejected.
    let valid_rec = MemProtMdRecord {
        accession: "P22222".to_owned(),
        tax_id: 9606,
        pdb_id: "2abc".to_owned(),
        chain_id: "A".to_owned(),
        resolution_angstrom: 2.1,
        tm_class: TransmemKind::AlphaHelical,
        modeled_intervals: vec![Span1Based {
            start_1based: 1,
            end_1based: 120,
        }],
        spans: vec![
            Span1Based {
                start_1based: 30,
                end_1based: 50,
            },
            Span1Based {
                start_1based: 70,
                end_1based: 90,
            },
        ],
        span_directions: vec![1, -1],
        spdx_license: CommercialSpdxLicense::CcBy40,
        inline_sequence: None,
    };
    assert!(validate_memprotmd_whole_chain(&valid_rec, 120).is_some());
    assert!(validate_memprotmd_whole_chain(&valid_rec, 85).is_none()); // Out-of-bounds span!
    let mut bad_dir = valid_rec.clone();
    bad_dir.span_directions = vec![1, 1]; // Non-alternating!
    assert!(validate_memprotmd_whole_chain(&bad_dir, 120).is_none());

    // Deterministic multi-PDB selection: higher modeled coverage beats better resolution.
    let mut shorter_hi_res = valid_rec.clone();
    shorter_hi_res.pdb_id = "1aaa".to_owned();
    shorter_hi_res.resolution_angstrom = 1.2;
    shorter_hi_res.modeled_intervals = vec![Span1Based {
        start_1based: 25,
        end_1based: 95,
    }];
    let best_a =
        select_best_memprotmd_by_accession(vec![shorter_hi_res.clone(), valid_rec.clone()]);
    let best_b = select_best_memprotmd_by_accession(vec![valid_rec.clone(), shorter_hi_res]);
    assert_eq!(best_a["P22222"].pdb_id, "2abc");
    assert_eq!(best_b["P22222"].pdb_id, "2abc");
}

#[test]
fn test_eukaryotic_alphatm_nag_parity_anti_sp_and_organellar_exclusion() {
    let spans = [
        Span1Based {
            start_1based: 30,
            end_1based: 50,
        },
        Span1Based {
            start_1based: 70,
            end_1based: 90,
        },
    ];
    let mut seq = vec![Residue::A; 120];
    // Put canonical N-X-T sequon at 1-based pos 60 (loop 1, between TM1 30..50 and TM2 70..90).
    seq[59] = Residue::N;
    seq[60] = Residue::G;
    seq[61] = Residue::T;
    let obs = vec![true; 120];
    let anchor_l1 = [NagOrientationAnchor {
        accession: "P22222".to_owned(),
        pdb_id: "2abc".to_owned(),
        chain_id: "A".to_owned(),
        pos_1based: 60,
        spdx_license: CommercialSpdxLicense::Cc010,
    }];

    // Eukaryotic AlphaTM with unverified rule-only SP: loop 0 MUST be omitted (Anti-SP safe),
    // while loops 1 and 2 are fully oriented (`Outside` on loop 1, `Inside` on loop 2)!
    let doms = synthesize_nag_oriented_topo_doms(&NagOrientationContext {
        seq: &seq,
        coarse_tax: CoarseTaxonomy::Euk,
        primary_class: TopoProteinClass::AlphaTm,
        parsed_transits: &[],
        verified_sorting: None,
        has_rule_only_sorting: true,
        tm_spans: &spans,
        slab_observed: &obs,
        earliest_modeled_1based: 1,
        anchors: &anchor_l1,
    });
    assert_eq!(doms.len(), 2);
    assert_eq!(doms[0].start_1based, 51);
    assert_eq!(doms[0].end_1based, 69);
    assert_eq!(doms[0].side, TopoDomSide::Outside);
    assert_eq!(doms[1].start_1based, 91);
    assert_eq!(doms[1].end_1based, 120);
    assert_eq!(doms[1].side, TopoDomSide::Inside);

    // Bacterial BetaOmp MUST NOT receive NAG Outside anchoring (PglB is periplasmic).
    let doms_bac = synthesize_nag_oriented_topo_doms(&NagOrientationContext {
        seq: &seq,
        coarse_tax: CoarseTaxonomy::Bac,
        primary_class: TopoProteinClass::BetaOmp,
        parsed_transits: &[],
        verified_sorting: None,
        has_rule_only_sorting: false,
        tm_spans: &spans,
        slab_observed: &obs,
        earliest_modeled_1based: 1,
        anchors: &anchor_l1,
    });
    assert!(doms_bac.is_empty());

    // Eukaryotic AlphaTM with parsed mTP transit peptide MUST be excluded from NAG anchoring.
    let mtp_ft = [ParsedTransitFt {
        end_1based: Some(20),
        kind: TransitKind::Mtp,
        evidence: FtEvidenceTier::RuleOnly,
        not_cleaved: false,
    }];
    let doms_mtp = synthesize_nag_oriented_topo_doms(&NagOrientationContext {
        seq: &seq,
        coarse_tax: CoarseTaxonomy::Euk,
        primary_class: TopoProteinClass::AlphaTm,
        parsed_transits: &mtp_ft,
        verified_sorting: None,
        has_rule_only_sorting: true,
        tm_spans: &spans,
        slab_observed: &obs,
        earliest_modeled_1based: 1,
        anchors: &anchor_l1,
    });
    assert!(doms_mtp.is_empty());

    // Conflicting NAG anchors on adjacent loops (loop 1 and loop 2) -> empty (fallback unoriented).
    seq[99] = Residue::N;
    seq[100] = Residue::A;
    seq[101] = Residue::S;
    let conflict_anchors = [
        anchor_l1[0].clone(),
        NagOrientationAnchor {
            accession: "P22222".to_owned(),
            pdb_id: "2abc".to_owned(),
            chain_id: "A".to_owned(),
            pos_1based: 100,
            spdx_license: CommercialSpdxLicense::Cc010,
        },
    ];
    let doms_conflict = synthesize_nag_oriented_topo_doms(&NagOrientationContext {
        seq: &seq,
        coarse_tax: CoarseTaxonomy::Euk,
        primary_class: TopoProteinClass::AlphaTm,
        parsed_transits: &[],
        verified_sorting: None,
        has_rule_only_sorting: false,
        tm_spans: &spans,
        slab_observed: &obs,
        earliest_modeled_1based: 1,
        anchors: &conflict_anchors,
    });
    assert!(doms_conflict.is_empty());
}

struct StrictV4FixturePaths {
    pvtax: PathBuf,
    sprot_path: PathBuf,
    u30_path: PathBuf,
    p3d_path: PathBuf,
    sorting_tsv: PathBuf,
    soluble_tsv: PathBuf,
    mpm_tsv: PathBuf,
    nag_tsv: PathBuf,
}

fn build_strict_v4_fixture(dir: &Path) -> StrictV4FixturePaths {
    let pvtax = build_synthetic_tax(dir);
    let seq_eco250 = deterministic_pseudo_seq(91_001, 90);
    let seq_eco305 = deterministic_pseudo_seq(91_002, 90);
    let mut seq_tat_sim_rev = deterministic_pseudo_seq(91_003, 90);
    seq_tat_sim_rev[4] = Residue::R;
    seq_tat_sim_rev[5] = Residue::R;
    let mut seq_tat_unrev = deterministic_pseudo_seq(91_004, 90);
    seq_tat_unrev[4] = Residue::R;
    seq_tat_unrev[5] = Residue::R;
    let mut seq_mpm_joined = deterministic_pseudo_seq(91_005, 110);
    // Sec/SPI (1..20) places loop 0 (21..29) Outside -> TM1 (30..50) Out->In -> loop 1 Inside
    // -> TM2 (70..90) In->Out -> loop 2 (91..110) Outside (lumenal, where OST adds NAG at pos 100).
    seq_mpm_joined[99] = Residue::N;
    seq_mpm_joined[100] = Residue::G;
    seq_mpm_joined[101] = Residue::T;
    let seq_mpm_conflict = deterministic_pseudo_seq(91_006, 95);
    let seq_inline_only = deterministic_pseudo_seq(91_007, 92);

    let (sprot_path, u30_path) = write_synthetic_vaults(
        dir,
        &[
            ("V40001", &seq_eco250),
            ("V40002", &seq_eco305),
            ("V40003", &seq_tat_sim_rev),
            ("V40004", &seq_tat_unrev),
            ("V40005", &seq_mpm_joined),
            ("V40006", &seq_mpm_conflict),
        ],
        &make_seq("MTTTTQQQQEEEERRRRDDDD", 84),
        &make_seq("MTTTTQQQQEEEERRRRDDDD", 83),
    );
    let p3d_path = dir.join("v4.p3d");
    let mut pw = StructureVaultWriter::new().with_spool_dir(dir);
    pw.add_chain(make_chain_input(
        "V40002",
        StructureSource::AfdbSwissProt,
        0,
        seq_eco305.clone(),
        Some(vec![91u8; seq_eco305.len()]),
    ))
    .expect("add afdb");
    pw.finish(&p3d_path).expect("finish p3d");

    let sorting_tsv = dir.join("v4_sorting.tsv");
    fs::write(
        &sorting_tsv,
        format!(
            "Entry\tEntry Name\tReviewed\tOrganism (ID)\tSignal peptide\tTransit peptide\tTransmembrane\tTopological domain\tIntramembrane\tLipidation\tSubcellular location [CC]\tKeywords\tPDB\tLength\tSequence\n\
             V40001\tS1_HUMAN\treviewed\t9606\tSIGNAL 1..18; /evidence=\"ECO:0000250\"\t\t\t\t\t\tSecreted\tSignal\t\t90\t{s1}\n\
             V40002\tS2_HUMAN\treviewed\t9606\tSIGNAL 1..18; /evidence=\"ECO:0000305\"\t\t\t\t\t\tSecreted\tSignal\t\t90\t{s2}\n\
             V40003\tT1_ECOLI\treviewed\t562\tSIGNAL 1..20; /note=\"Tat-type signal\"; /evidence=\"ECO:0000250\"\t\t\t\t\t\tPeriplasm\tSignal\t\t90\t{s3}\n\
             V40004\tT2_ECOLI\tunreviewed\t562\tSIGNAL 1..20; /note=\"Tat-type signal\"; /evidence=\"ECO:0000255\"\t\t\t\t\t\tPeriplasm\tSignal\t\t90\t{s4}\n\
             V40005\tM1_HUMAN\treviewed\t9606\tSIGNAL 1..20; /evidence=\"ECO:0000269\"\t\tTRANSMEM 30..50; /note=\"Helical\"; /evidence=\"ECO:0000255\"\t\t\t\tMembrane\tTransmembrane\t\t110\t{s5}\n\
             V40007\tI1_HUMAN\tunreviewed\t9606\tSIGNAL 1..19; /evidence=\"ECO:0000269\"\t\t\t\t\t\tSecreted\tSignal\t\t92\t{s7}\n",
            s1 = seq_to_string(&seq_eco250),
            s2 = seq_to_string(&seq_eco305),
            s3 = seq_to_string(&seq_tat_sim_rev),
            s4 = seq_to_string(&seq_tat_unrev),
            s5 = seq_to_string(&seq_mpm_joined),
            s7 = seq_to_string(&seq_inline_only),
        ),
    )
    .expect("write sorting");

    let soluble_tsv = dir.join("v4_soluble.tsv");
    fs::write(
        &soluble_tsv,
        format!(
            "Entry\tEntry Name\tReviewed\tOrganism (ID)\tSubcellular location [CC]\tKeywords\tPDB\tLength\tSequence\thard_negative_clan\n\
             V40006\tC1_HUMAN\treviewed\t9606\tSUBCELLULAR LOCATION: Cytoplasm {{ECO:0000269|PubMed:1}}.\tCytoplasm\t\t95\t{s6}\tWalker-A\n",
            s6 = seq_to_string(&seq_mpm_conflict),
        ),
    )
    .expect("write soluble");

    let mpm_tsv = dir.join("v4_mpm.tsv");
    fs::write(
        &mpm_tsv,
        format!(
            "accession\ttax_id\tpdb_id\tchain_id\tresolution\ttm_class\tspans\tspan_directions\tmodeled_intervals\tspdx_license\tsequence\n\
             V40005\t9606\t5abc\tA\t2.2\talpha\t30..50;70..90\t1;-1\t21..110\tCC-BY-4.0\t{s5}\n\
             V40006\t9606\t6abc\tA\t2.0\talpha\t25..45\t1\t1..95\tCC-BY-4.0\t{s6}\n",
            s5 = seq_to_string(&seq_mpm_joined),
            s6 = seq_to_string(&seq_mpm_conflict),
        ),
    )
    .expect("write mpm");

    let nag_tsv = dir.join("v4_nag.tsv");
    fs::write(
        &nag_tsv,
        "accession\tpdb_id\tchain_id\tpos_1based\tspdx_license\n\
         V40005\t5abc\tA\t100\tCC0-1.0\n",
    )
    .expect("write nag");

    StrictV4FixturePaths {
        pvtax,
        sprot_path,
        u30_path,
        p3d_path,
        sorting_tsv,
        soluble_tsv,
        mpm_tsv,
        nag_tsv,
    }
}

#[test]
fn test_strict_v4_evidence_monotone_motifs_reviewed_gate_memprotmd_join_and_zero_slab() {
    let dir = tempfile::tempdir().expect("tempdir");
    let fx = build_strict_v4_fixture(dir.path());
    let out_dir = dir.path().join("out_v4");
    let mpm_paths = [fx.mpm_tsv];
    let nag_paths = [fx.nag_tsv];
    let mut cfg = TopoExtractConfig::with_defaults(TopoExtractPaths {
        u30_vault: &fx.u30_path,
        sprot_vault: &fx.sprot_path,
        p3d_vault: &fx.p3d_path,
        tax_pvtax: &fx.pvtax,
        sorting_tm_tsv: &fx.sorting_tsv,
        soluble_pe1_tsv: &fx.soluble_tsv,
        exclude_tsvs: &[],
        exclude_fastas: &[],
        out_dir: &out_dir,
    });
    cfg.msa_mode = MsaExtractMode::PrimaryCluster;
    cfg.shard_format = PvtshdFormatVersion::V3;
    cfg.memprotmd_tsvs = &mpm_paths;
    cfg.nag_anchors_tsvs = &nag_paths;

    let manifest = run_topo_extract_pipeline(&cfg).expect("run v4 pipeline");
    assert_eq!(manifest.format_magic, "PVTSHD03");
    assert_eq!(manifest.struct3d_channels, 6);
    assert_eq!(manifest.skipped.skipped_memprotmd_soluble_conflict, 1);
    assert_eq!(manifest.skipped.skipped_strict_v4_evidence, 1);

    let prov = manifest
        .clean_v4_provenance
        .as_ref()
        .expect("clean_v4_provenance");
    assert_eq!(prov.silver_slab_3d_count, 0);
    assert_eq!(prov.unannotated_or_250_silver_count, 0);
    assert_eq!(prov.memprotmd_admitted_count, 1);
    assert_eq!(prov.memprotmd_nag_oriented_count, 1);
    assert!(prov.state_3di_covered_residues > 0);
    assert!(
        manifest
            .cross_fold_verification
            .as_ref()
            .expect("cross_fold")
            .is_zero()
    );

    let raw = fs::read(out_dir.join("shard_000.pvtshd")).expect("read v4 shard");
    let view = PvtshdShardView::parse_and_validate(&raw).expect("validate v4 shard");
    let accs: Vec<&str> = (0..view.records.len())
        .filter_map(|i| view.accession(i))
        .collect();
    assert_eq!(accs, vec!["V40002", "V40003", "V40005", "V40007"]);
    let r5 = view.records[2];
    assert_eq!(r5.label_tier, LabelSourceTier::GoldMemProtMd as u8);
    assert_eq!(r5.cleavage_pos, 20);
    assert_ne!(r5.presence_flags & presence_flags::HAS_MEMPROTMD_LABEL, 0);
    assert_ne!(r5.presence_flags & presence_flags::HAS_ORIENTED_TOPO_DOM, 0);
    assert_ne!(r5.presence_flags & presence_flags::HAS_GOLD269_CLEAVAGE, 0);
}

#[test]
fn test_gold_memprotmd_alpha_headgroup_collar_and_nag_protection() {
    use pvault_topo_train::crf_labels::{
        CrfMaskBuildSpec, SilverSlabNonTmPolicy, SortingPrefixSpec, Span1Based,
        build_crf_label_masks, verify_label_mask_satisfiable_with_min_tm_duration,
    };

    // Oriented AlphaTM (`MEMPROTMD_ALPHA_COLLAR` ±5 aa) with verified Sec/SPI 1..20,
    // acyl-tail core 30..42 (13 aa, TM_OUT_TO_IN) and 70..82 (13 aa, TM_IN_TO_OUT), plus a
    // covalent NAG anchor at 1-based pos 85 (within 5 aa of core 2 C-end 82).
    let obs = vec![true; 110];
    let alpha = build_crf_label_masks(&CrfMaskBuildSpec {
        seq_len: 110,
        primary_class: TopoProteinClass::AlphaTm,
        coarse_tax: CoarseTaxonomy::Euk,
        verified_sorting: Some(SortingPrefixSpec {
            state_bit: crf_state::SEC_SPI,
            exact_end_1based: Some(20),
        }),
        has_rule_only_sorting: false,
        tm_spans: &[
            Span1Based {
                start_1based: 30,
                end_1based: 42,
            },
            Span1Based {
                start_1based: 70,
                end_1based: 82,
            },
        ],
        topo_doms: &[
            ParsedTopoDomFt {
                start_1based: 21,
                end_1based: 29,
                side: TopoDomSide::Outside,
                evidence: FtEvidenceTier::Gold269,
            },
            ParsedTopoDomFt {
                start_1based: 43,
                end_1based: 69,
                side: TopoDomSide::Inside,
                evidence: FtEvidenceTier::Gold269,
            },
            ParsedTopoDomFt {
                start_1based: 83,
                end_1based: 110,
                side: TopoDomSide::Outside,
                evidence: FtEvidenceTier::Gold269,
            },
        ],
        intramems: &[],
        slab_observed: Some(&obs),
        silver_slab_non_tm_policy: SilverSlabNonTmPolicy::MEMPROTMD_ALPHA_COLLAR,
        protected_loop_positions_1based: &[85],
        min_tm_duration_aa: 10,
    })
    .expect("oriented GoldMemProtMd AlphaTM collar mask");
    assert!(verify_label_mask_satisfiable_with_min_tm_duration(
        &alpha.label_masks,
        10
    ));
    assert_eq!(alpha.label_masks[19], crf_state::SEC_SPI);
    assert_eq!(alpha.label_masks[23], crf_state::OUTSIDE);
    assert_eq!(
        alpha.label_masks[24],
        crf_state::OUTSIDE | crf_state::ALPHA_TM_OUT_TO_IN
    );
    assert_eq!(
        alpha.label_masks[28],
        crf_state::OUTSIDE | crf_state::ALPHA_TM_OUT_TO_IN
    );
    assert_eq!(alpha.label_masks[29], crf_state::ALPHA_TM_OUT_TO_IN);
    assert_eq!(alpha.label_masks[41], crf_state::ALPHA_TM_OUT_TO_IN);
    assert_eq!(
        alpha.label_masks[42],
        crf_state::INSIDE | crf_state::ALPHA_TM_OUT_TO_IN
    );
    assert_eq!(
        alpha.label_masks[46],
        crf_state::INSIDE | crf_state::ALPHA_TM_OUT_TO_IN
    );
    assert_eq!(alpha.label_masks[47], crf_state::INSIDE);
    assert_eq!(alpha.label_masks[63], crf_state::INSIDE);
    // C-collar of span 2 widens pos 83..84, then STOPS at NAG pos 85 (idx 84).
    assert_eq!(
        alpha.label_masks[82],
        crf_state::OUTSIDE | crf_state::ALPHA_TM_IN_TO_OUT
    );
    assert_eq!(
        alpha.label_masks[83],
        crf_state::OUTSIDE | crf_state::ALPHA_TM_IN_TO_OUT
    );
    assert_eq!(alpha.label_masks[84], crf_state::OUTSIDE);
    assert_eq!(alpha.label_masks[85], crf_state::OUTSIDE);
}

#[test]
fn test_gold_memprotmd_beta_and_unoriented_headgroup_collar() {
    use pvault_topo_train::crf_labels::{
        CrfMaskBuildSpec, SilverSlabNonTmPolicy, Span1Based, build_crf_label_masks,
        verify_label_mask_satisfiable_with_min_tm_duration,
    };

    let obs = vec![true; 80];
    // 1. Oriented BetaOMP (`MEMPROTMD_BETA_COLLAR` ±3 aa) with 6-aa acyl-tail core strands.
    let beta = build_crf_label_masks(&CrfMaskBuildSpec {
        seq_len: 80,
        primary_class: TopoProteinClass::BetaOmp,
        coarse_tax: CoarseTaxonomy::Bac,
        verified_sorting: None,
        has_rule_only_sorting: false,
        tm_spans: &[
            Span1Based {
                start_1based: 20,
                end_1based: 25,
            },
            Span1Based {
                start_1based: 45,
                end_1based: 50,
            },
        ],
        topo_doms: &[
            ParsedTopoDomFt {
                start_1based: 1,
                end_1based: 19,
                side: TopoDomSide::Periplasmic,
                evidence: FtEvidenceTier::Curated305,
            },
            ParsedTopoDomFt {
                start_1based: 26,
                end_1based: 44,
                side: TopoDomSide::Outside,
                evidence: FtEvidenceTier::Curated305,
            },
            ParsedTopoDomFt {
                start_1based: 51,
                end_1based: 80,
                side: TopoDomSide::Periplasmic,
                evidence: FtEvidenceTier::Curated305,
            },
        ],
        intramems: &[],
        slab_observed: Some(&obs),
        silver_slab_non_tm_policy: SilverSlabNonTmPolicy::MEMPROTMD_BETA_COLLAR,
        protected_loop_positions_1based: &[],
        min_tm_duration_aa: 10,
    })
    .expect("oriented GoldMemProtMd BetaOMP collar mask");
    assert!(verify_label_mask_satisfiable_with_min_tm_duration(
        &beta.label_masks,
        10
    ));
    assert_eq!(beta.label_masks[15], crf_state::OMP_PERIPLASM);
    assert_eq!(
        beta.label_masks[16],
        crf_state::OMP_PERIPLASM | crf_state::BETA_OMP_IN_TO_OUT
    );
    assert_eq!(beta.label_masks[19], crf_state::BETA_OMP_IN_TO_OUT);
    assert_eq!(
        beta.label_masks[25],
        crf_state::OMP_OUTSIDE | crf_state::BETA_OMP_IN_TO_OUT
    );
    assert_eq!(beta.label_masks[28], crf_state::OMP_OUTSIDE);

    // 2. Unoriented AlphaTM (`MEMPROTMD_ALPHA_COLLAR` ±5 aa): collar becomes ALPHA_WILDCARD_MASK
    // while deep observed loops stay ALPHA_LOOP_MASK and core stays ALPHA_TM_MASK.
    let unoriented = build_crf_label_masks(&CrfMaskBuildSpec {
        seq_len: 80,
        primary_class: TopoProteinClass::AlphaTm,
        coarse_tax: CoarseTaxonomy::Bac,
        verified_sorting: None,
        has_rule_only_sorting: false,
        tm_spans: &[Span1Based {
            start_1based: 30,
            end_1based: 42,
        }],
        topo_doms: &[],
        intramems: &[],
        slab_observed: Some(&obs),
        silver_slab_non_tm_policy: SilverSlabNonTmPolicy::MEMPROTMD_ALPHA_COLLAR,
        protected_loop_positions_1based: &[],
        min_tm_duration_aa: 10,
    })
    .expect("unoriented GoldMemProtMd AlphaTM collar mask");
    assert_eq!(unoriented.label_masks[23], crf_state::ALPHA_LOOP_MASK);
    assert_eq!(unoriented.label_masks[24], crf_state::ALPHA_WILDCARD_MASK);
    assert_eq!(unoriented.label_masks[29], crf_state::ALPHA_TM_MASK);
    assert_eq!(unoriented.label_masks[42], crf_state::ALPHA_WILDCARD_MASK);
    assert_eq!(unoriented.label_masks[47], crf_state::ALPHA_LOOP_MASK);
}

#[test]
fn test_gold_memprotmd_headgroup_collar_preserves_short_inter_tm_loop_separators() {
    use pvault_topo_train::crf_labels::{
        CrfMaskBuildSpec, SilverSlabNonTmPolicy, Span1Based, build_crf_label_masks,
        verify_label_mask_satisfiable_with_min_tm_duration,
    };

    // 1. Unoriented AlphaTM with short 5-aa and 10-aa observed inter-TM loops (including 7-aa
    // cores matching A0A0A0WEU2) under `MEMPROTMD_ALPHA_COLLAR` (±5 aa) and min_d = 10.
    let obs_a = vec![true; 120];
    let alpha_spans = [
        Span1Based {
            start_1based: 20,
            end_1based: 26, // 7-aa core; outer N-collar=5, inner C-collar=2 -> 14 aa (>=10)
        },
        Span1Based {
            start_1based: 32, // 5-aa gap (pos 27..31 -> idx 26..31)
            end_1based: 38,   // 7-aa core; inner N-collar=2, inner C-collar=4 -> 13 aa (>=10)
        },
        Span1Based {
            start_1based: 49, // 10-aa gap (pos 39..48 -> idx 38..48)
            end_1based: 61,
        },
    ];
    let alpha = build_crf_label_masks(&CrfMaskBuildSpec {
        seq_len: 120,
        primary_class: TopoProteinClass::AlphaTm,
        coarse_tax: CoarseTaxonomy::Euk,
        verified_sorting: None,
        has_rule_only_sorting: false,
        tm_spans: &alpha_spans,
        topo_doms: &[],
        intramems: &[],
        slab_observed: Some(&obs_a),
        silver_slab_non_tm_policy: SilverSlabNonTmPolicy::MEMPROTMD_ALPHA_COLLAR,
        protected_loop_positions_1based: &[],
        min_tm_duration_aa: 10,
    })
    .expect("short-loop unoriented GoldMemProtMd AlphaTM must remain D=10 satisfiable");
    assert!(verify_label_mask_satisfiable_with_min_tm_duration(
        &alpha.label_masks,
        10
    ));
    let is_strict_alpha_loop =
        |m: u16| (m & crf_state::ALPHA_TM_MASK) == 0 && (m & crf_state::ALPHA_LOOP_MASK) != 0;
    // 5-aa gap (idx 26..31): c_cap=2 (idx 26,27), midpoint idx 28 strictly loop, n_cap=2 (idx 29,30).
    assert_eq!(alpha.label_masks[27], crf_state::ALPHA_WILDCARD_MASK);
    assert!(is_strict_alpha_loop(alpha.label_masks[28]));
    assert_eq!(alpha.label_masks[29], crf_state::ALPHA_WILDCARD_MASK);
    // 10-aa gap (idx 38..48): c_cap=4 (38..42), midpoints idx 42,43 strictly loop, n_cap=4 (44..48).
    assert!(is_strict_alpha_loop(alpha.label_masks[42]));
    assert!(is_strict_alpha_loop(alpha.label_masks[43]));

    // 2. Unoriented BetaOMP with short 3-aa and 5-aa observed periplasmic turns under ±3 aa collar.
    let obs_b = vec![true; 80];
    let beta_spans = [
        Span1Based {
            start_1based: 15,
            end_1based: 20,
        },
        Span1Based {
            start_1based: 24, // 3-aa turn (idx 20..23): c_cap=1, mid idx 21 strict loop, n_cap=1
            end_1based: 29,
        },
        Span1Based {
            start_1based: 35, // 5-aa turn (idx 29..34): c_cap=2, mid idx 31 strict loop, n_cap=2
            end_1based: 40,
        },
    ];
    let beta = build_crf_label_masks(&CrfMaskBuildSpec {
        seq_len: 80,
        primary_class: TopoProteinClass::BetaOmp,
        coarse_tax: CoarseTaxonomy::Bac,
        verified_sorting: None,
        has_rule_only_sorting: false,
        tm_spans: &beta_spans,
        topo_doms: &[],
        intramems: &[],
        slab_observed: Some(&obs_b),
        silver_slab_non_tm_policy: SilverSlabNonTmPolicy::MEMPROTMD_BETA_COLLAR,
        protected_loop_positions_1based: &[],
        min_tm_duration_aa: 10,
    })
    .expect("short-turn unoriented GoldMemProtMd BetaOMP must be satisfiable");
    assert!(verify_label_mask_satisfiable_with_min_tm_duration(
        &beta.label_masks,
        10
    ));
    let is_strict_omp_loop =
        |m: u16| (m & crf_state::BETA_OMP_MASK) == 0 && (m & crf_state::OMP_LOOP_MASK) != 0;
    assert!(is_strict_omp_loop(beta.label_masks[21]));
    assert!(is_strict_omp_loop(beta.label_masks[31]));
}

#[test]
fn test_hoisted_pass1_profile_long_query_uses_i32_simd_parity() {
    use pvault_topo_train::quarantine_homolog::{
        HoistedPairwiseQuery, LocalHomologIndex, LocalHomologScratch, PairwiseSwDbStats,
        PairwiseSwScratch,
    };

    // Build deterministic 1,200-aa (> 1024 aa) query, homologous target (shared 80-aa domain at
    // ~75% identity in unrelated flanks), and non-homologous decoy.
    let mut rng = 0x517C_C1B7_2722_0A95u64;
    let mut rand_seq = |len: usize| -> Vec<Residue> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            out.push(Residue::ALL[(rng >> 33) as usize % 20]);
        }
        out
    };
    let query = rand_seq(1_200);
    let mut homolog = rand_seq(1_250);
    for k in 0..80 {
        homolog[600 + k] = if k % 4 == 0 {
            Residue::ALL[(query[400 + k].as_usize() + 1) % 20]
        } else {
            query[400 + k]
        };
    }
    let decoy = rand_seq(1_250);

    let seqs: [&[Residue]; 3] = [&query, &homolog, &decoy];
    let db_stats = PairwiseSwDbStats::from_sequences(&seqs);
    let hoisted = HoistedPairwiseQuery::new(&query, db_stats);
    assert!(
        hoisted.uses_i32_simd_full(),
        "1,200-aa (>1024 aa) query MUST activate 8-lane StripedLocalSwProfileI32 (negative -11/-1 gaps)"
    );

    let mut pw_scratch = PairwiseSwScratch::default();
    assert!(hoisted.matches_target(&homolog, &mut pw_scratch));
    assert!(!hoisted.matches_target(&decoy, &mut pw_scratch));

    // Exact parity against LocalHomologIndex::find_oracle_match_exhaustive.
    let mut offsets = vec![0u32];
    let mut residues = Vec::new();
    residues.extend_from_slice(&decoy);
    offsets.push(u32::try_from(residues.len()).expect("u32 len"));
    residues.extend_from_slice(&homolog);
    offsets.push(u32::try_from(residues.len()).expect("u32 len"));
    let idx = LocalHomologIndex::build(offsets, residues).expect("build long-query index");
    let mut q_scratch = LocalHomologScratch::default();
    let hit = idx
        .find_oracle_match_exhaustive(&query, &mut q_scratch)
        .expect("exhaustive I32 SIMD sweep must detect 1,200-aa homolog");
    assert_eq!(hit.oracle_idx, 1);
    assert!(!hit.is_nterm);
}

#[test]
fn test_pvtshd04_layout_roundtrip_and_fail_closed_validation() {
    use pvault_topo_train::types::{
        PVTSHD_V4_MAGIC, STRUCT_3D_CHANNELS_V4, loc10_bits, mem_assoc4_bits, v5_supervision_flags,
    };

    assert_eq!(core::mem::size_of::<RawTopoRecord>(), 64);
    assert_eq!(core::mem::offset_of!(RawTopoRecord, loc10_mask), 56);
    assert_eq!(core::mem::offset_of!(RawTopoRecord, mem_assoc4_mask), 58);
    assert_eq!(
        core::mem::offset_of!(RawTopoRecord, v5_supervision_flags),
        59
    );
    assert_eq!(core::mem::offset_of!(RawTopoRecord, reserved_v4), 60);
    assert_eq!(
        PvtshdFormatVersion::from_header_tuple(PVTSHD_V4_MAGIC, 4, 6),
        Some(PvtshdFormatVersion::V4)
    );
    assert_eq!(
        PvtshdFormatVersion::from_header_tuple(PVTSHD_V4_MAGIC, 4, 10),
        None
    );

    let dir = tempfile::tempdir().expect("tempdir");
    let len = 24usize;
    let base_item = ExtractedProteinItem {
        accession: "V50001".to_owned(),
        record: RawTopoRecord {
            res_offset: 0,
            seq_hash64: 0xDEAD_BEEF_0001,
            cluster_id: 1,
            sprot_cluster_id: 2,
            tax_id: 9606,
            msa_depth: 5,
            n_eff: 4.0,
            slab_orientation_score: 0.0,
            seq_len: u16::try_from(len).expect("len"),
            cleavage_pos: 0,
            presence_flags: presence_flags::HAS_3D_FEATURES,
            tm_span_count: 0,
            primary_class: TopoProteinClass::Globular as u8,
            label_tier: LabelSourceTier::Gold269 as u8,
            coarse_tax: CoarseTaxonomy::Euk as u8,
            cv_fold: 0,
            afdb_mean_plddt: 88,
            slab_source: SlabSourceKind::None as u8,
            cluster_source: 1,
            lineage_tax6: LineageTax6::EukNonPlastid as u8,
            loc10_mask: loc10_bits::CYTOPLASM | loc10_bits::NUCLEUS,
            mem_assoc4_mask: mem_assoc4_bits::SOLUBLE,
            v5_supervision_flags: v5_supervision_flags::HAS_TOPOLOGY_CRF_LABEL
                | v5_supervision_flags::HAS_LOC10_LABEL
                | v5_supervision_flags::HAS_MEM_ASSOC4_LABEL
                | v5_supervision_flags::IS_HARD_NEG_SOLENOID,
            reserved_v4: [0u8; 4],
        },
        aa_u8: vec![0u8; len],
        label_mask_u16: vec![crf_state::INSIDE; len],
        col_flags_u8: vec![col_flags::pack_v3(true, true, Some(State3Di::S2)); len],
        msa_profile_f32: vec![0.0f32; len * MSA_PROFILE_CHANNELS],
        struct_3d_f32: vec![0.0f32; len * STRUCT_3D_CHANNELS_V4],
    };

    let mut b = PvtshdShardBuilder::new_with_version(0, PvtshdFormatVersion::V4);
    b.push(&base_item).expect("push v4");
    let p = dir.path().join("v4_ok.pvtshd");
    b.write_staged_file(&p, "shard_000.pvtshd".to_owned())
        .expect("write v4");
    let raw_ok = fs::read(&p).expect("read");
    let view = PvtshdShardView::parse_and_validate(&raw_ok).expect("valid v4");
    assert_eq!(view.format, PvtshdFormatVersion::V4);
    assert_eq!(
        view.records[0].loc10_mask,
        loc10_bits::CYTOPLASM | loc10_bits::NUCLEUS
    );
    assert_eq!(view.records[0].mem_assoc4_mask, mem_assoc4_bits::SOLUBLE);
    assert_ne!(
        view.records[0].v5_supervision_flags & v5_supervision_flags::IS_HARD_NEG_SOLENOID,
        0
    );

    // Fail-closed: Plastid bit set on EukNonPlastid violates LOC10_TAX_MASK!
    let mut bad_tax = base_item.clone();
    bad_tax.record.loc10_mask |= loc10_bits::PLASTID;
    let mut b_bad = PvtshdShardBuilder::new_with_version(0, PvtshdFormatVersion::V4);
    b_bad.push(&bad_tax).expect("push bad tax");
    let p_bad = dir.path().join("v4_bad_tax.pvtshd");
    b_bad
        .write_staged_file(&p_bad, "bad.pvtshd".to_owned())
        .expect("write bad tax");
    assert!(PvtshdShardView::parse_and_validate(&fs::read(&p_bad).expect("read bad")).is_err());

    // Fail-closed: reserved loc10_mask bit 10 set!
    let mut bad_res = base_item;
    bad_res.record.loc10_mask |= 1 << 10;
    let mut b_res = PvtshdShardBuilder::new_with_version(0, PvtshdFormatVersion::V4);
    b_res.push(&bad_res).expect("push bad res");
    let p_res = dir.path().join("v4_bad_res.pvtshd");
    b_res
        .write_staged_file(&p_res, "bad_res.pvtshd".to_owned())
        .expect("write bad res");
    assert!(PvtshdShardView::parse_and_validate(&fs::read(&p_res).expect("read bad res")).is_err());
}

fn write_rm197_v5_fixture(
    dir: &Path,
) -> (
    PathBuf,
    PathBuf,
    PathBuf,
    PathBuf,
    PathBuf,
    PathBuf,
    PathBuf,
) {
    let pvtax = build_synthetic_tax(dir);
    let seq_sptm = deterministic_pseudo_seq(91_001, 140);
    let seq_long = deterministic_pseudo_seq(91_002, 1_050);
    let seq_loc_only = deterministic_pseudo_seq(91_003, 120);
    let seq_peri = deterministic_pseudo_seq(91_004, 110);

    let (sprot_path, u30_path) = write_synthetic_vaults(
        dir,
        &[
            ("R50001", &seq_sptm),
            ("R50002", &seq_long),
            ("R50003", &seq_loc_only),
            ("R50004", &seq_peri),
        ],
        &deterministic_pseudo_seq(91_090, 90),
        &deterministic_pseudo_seq(91_091, 90),
    );
    let p3d_path = dir.join("empty_v5.p3d");
    let mut pw = StructureVaultWriter::new().with_spool_dir(dir);
    pw.add_chain(make_chain_input(
        "R50001",
        StructureSource::AfdbSwissProt,
        0,
        seq_sptm.clone(),
        Some(vec![90u8; seq_sptm.len()]),
    ))
    .expect("add afdb");
    pw.finish(&p3d_path).expect("finish");

    let sorting_tsv = dir.join("sorting_v5.tsv");
    fs::write(
        &sorting_tsv,
        "Entry\tEntry Name\tOrganism (ID)\tSignal peptide\tTransit peptide\tTransmembrane\tTopological domain\tIntramembrane\tLipidation\tSubcellular location [CC]\tKeywords\tPDB\tLength\n\
         R50001\tSPTM_HUMAN\t9606\tSIGNAL 1..22; /evidence=\"ECO:0000269|PubMed:1\"\t\tTRANSMEM 60..80; /note=\"Helical\"; /evidence=\"ECO:0000255\"\t\t\t\tSUBCELLULAR LOCATION: Cell membrane {ECO:0000269|PubMed:1}.\tSignal;Transmembrane\t\t140\n\
         R50003\tLOC_HUMAN\t9606\t\t\tTRANSMEM 20..40; /note=\"Helical\"; /evidence=\"ECO:0000255\"\t\t\t\tSUBCELLULAR LOCATION: Endoplasmic reticulum membrane {ECO:0000269|PubMed:1}; Single-pass membrane protein {ECO:0000255}.\tTransmembrane\t\t120\n",
    )
    .expect("write sorting");

    let soluble_tsv = dir.join("soluble_v5.tsv");
    fs::write(
        &soluble_tsv,
        "Entry\tEntry Name\tOrganism (ID)\tSubcellular location [CC]\tKeywords\tPDB\tLength\n\
         R50002\tLONG_HUMAN\t9606\tSUBCELLULAR LOCATION: Cytoplasm {ECO:0000269|PubMed:1}.\tCytoplasm\t\t1050\n",
    )
    .expect("write soluble");

    let loc10_tsv = dir.join("loc10_v5.tsv");
    let seq_str = |s: &[Residue]| -> String { s.iter().map(|r| r.to_char()).collect() };
    fs::write(
        &loc10_tsv,
        format!(
            "Entry\tEntry Name\tOrganism (ID)\tSubcellular location [CC]\tTransmembrane\tLipidation\tSignal peptide\tTransit peptide\tKeywords\tSequence\n\
             R50001\tSPTM_HUMAN\t9606\tSUBCELLULAR LOCATION: Cell membrane {{ECO:0000269|PubMed:1}}; Single-pass type I membrane protein {{ECO:0000255}}.\tTRANSMEM 60..80; /evidence=\"ECO:0000255\"\t\tSIGNAL 1..22; /evidence=\"ECO:0000269\"\t\tSignal;Transmembrane\t{}\n\
             R50002\tLONG_HUMAN\t9606\tSUBCELLULAR LOCATION: Cytoplasm {{ECO:0000269|PubMed:1}}.\t\t\t\t\tCytoplasm\t{}\n\
             R50003\tLOC_HUMAN\t9606\tSUBCELLULAR LOCATION: Endoplasmic reticulum membrane {{ECO:0000269|PubMed:1}}; Single-pass membrane protein {{ECO:0000255}}.\tTRANSMEM 20..40; /evidence=\"ECO:0000255\"\t\t\t\tTransmembrane\t{}\n\
             R50004\tPERI_ECOLI\t562\tSUBCELLULAR LOCATION: Periplasm {{ECO:0000269|PubMed:1}}.\t\t\t\t\tPeriplasm\t{}\n",
            seq_str(&seq_sptm),
            seq_str(&seq_long),
            seq_str(&seq_loc_only),
            seq_str(&seq_peri),
        ),
    )
    .expect("write loc10");
    (
        pvtax,
        sprot_path,
        u30_path,
        p3d_path,
        sorting_tsv,
        soluble_tsv,
        loc10_tsv,
    )
}

#[test]
fn test_rm197_partial_gold_sptm_loc10_and_hard_neg_solenoid_pipeline() {
    use pvault_topo_train::crf_labels::ANY_MATURE_MASK;
    use pvault_topo_train::types::{loc10_bits, mem_assoc4_bits, v5_supervision_flags};

    let dir = tempfile::tempdir().expect("tempdir");
    let (pvtax, sprot_path, u30_path, p3d_path, sorting_tsv, soluble_tsv, loc10_tsv) =
        write_rm197_v5_fixture(dir.path());
    let out_dir = dir.path().join("out_v5");
    let loc10_paths = [loc10_tsv];
    let mut cfg = TopoExtractConfig::with_defaults(TopoExtractPaths {
        u30_vault: &u30_path,
        sprot_vault: &sprot_path,
        p3d_vault: &p3d_path,
        tax_pvtax: &pvtax,
        sorting_tm_tsv: &sorting_tsv,
        soluble_pe1_tsv: &soluble_tsv,
        exclude_tsvs: &[],
        exclude_fastas: &[],
        out_dir: &out_dir,
    });
    cfg.msa_mode = MsaExtractMode::PrimaryCluster;
    cfg.loc10_tsvs = &loc10_paths;

    let manifest = run_topo_extract_pipeline(&cfg).expect("run v5 pipeline");
    assert_eq!(manifest.format_magic, "PVTSHD04");
    assert_eq!(manifest.format_version, 4);
    let v5 = manifest.clean_v5_summary.as_ref().expect("v5 summary");
    assert_eq!(v5.partial_gold_sp_tm_count, 1);
    assert_eq!(v5.hard_negative_solenoid_count, 1);
    assert_eq!(v5.loc10_only_count, 1);
    assert_eq!(v5.topology_crf_count, 2);
    assert_eq!(v5.loc10_labeled_count, 3);

    let raw = fs::read(out_dir.join("shard_000.pvtshd")).expect("read v5 shard");
    let view = PvtshdShardView::parse_and_validate(&raw).expect("validate v5 shard");
    assert_eq!(view.records.len(), 3);
    for i in 0..view.records.len() {
        let acc = view.accession(i).expect("acc");
        let rec = view.records[i];
        let s0 = usize::try_from(rec.res_offset).expect("off");
        let masks = &view.label_mask_u16[s0..s0 + usize::from(rec.seq_len)];
        match acc {
            "R50001" => {
                assert_eq!(rec.cleavage_pos, 22);
                assert_eq!(rec.tm_span_count, 0);
                assert_ne!(
                    rec.v5_supervision_flags & v5_supervision_flags::IS_PARTIAL_GOLD_SP_TM,
                    0
                );
                assert_ne!(
                    rec.v5_supervision_flags & v5_supervision_flags::HAS_TOPOLOGY_CRF_LABEL,
                    0
                );
                assert_eq!(rec.loc10_mask, loc10_bits::CELL_MEMBRANE);
                assert_eq!(rec.mem_assoc4_mask, mem_assoc4_bits::TRANSMEMBRANE);
                assert!(masks[..22].iter().all(|&m| m == crf_state::SEC_SPI));
                assert!(masks[22..].iter().all(|&m| m == ANY_MATURE_MASK));
            }
            "R50002" => {
                assert_ne!(
                    rec.v5_supervision_flags & v5_supervision_flags::IS_HARD_NEG_SOLENOID,
                    0
                );
                assert_eq!(rec.loc10_mask, loc10_bits::CYTOPLASM);
                assert_eq!(rec.mem_assoc4_mask, mem_assoc4_bits::SOLUBLE);
            }
            "R50003" => {
                assert_eq!(
                    rec.v5_supervision_flags & v5_supervision_flags::HAS_TOPOLOGY_CRF_LABEL,
                    0
                );
                assert_eq!(rec.loc10_mask, loc10_bits::ER);
                assert_eq!(rec.mem_assoc4_mask, mem_assoc4_bits::TRANSMEMBRANE);
                assert!(masks.iter().all(|&m| m == crf_state::ALL_VALID_MASK));
            }
            other => panic!("unexpected record {other}"),
        }
    }
}

#[test]
fn test_anti_snowballing_nterm_cv_edges() {
    use pvault_topo_train::folds::assign_pairwise_sw_stratified_folds_detailed;

    fn mk<'a>(cid: u32, acc: &'a str, seq: &'a [Residue]) -> PairwiseFoldCandidate<'a> {
        PairwiseFoldCandidate {
            key: FoldCandidateKey {
                cluster_key: CanonicalClusterKey::UniRef30(cid),
                u30_cid: Some(cid),
                sprot_cid: None,
                seq_hash64: u64::from(cid),
                primary_class: TopoProteinClass::SecSpi,
                label_tier: LabelSourceTier::Gold269,
                has_topology_crf_label: true,
                loc10_mask: 0,
            },
            accession: acc,
            seq,
        }
    }

    let hydro_prefix: Vec<Residue> = "MLLLLLLLLLLLLLLVVVVVVAA"
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let mut seq_h1 = hydro_prefix.clone();
    seq_h1.extend(deterministic_pseudo_seq(88_001, 90));
    let mut seq_h2 = hydro_prefix;
    seq_h2.extend(deterministic_pseudo_seq(88_002, 90));

    let hc_prefix: Vec<Residue> = "MKQWRDEHNPSTGYCKQWRDEHNPSTGYCK"
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let mut seq_p1 = hc_prefix.clone();
    seq_p1.extend(deterministic_pseudo_seq(88_003, 90));
    let mut seq_p2 = hc_prefix;
    seq_p2.extend(deterministic_pseudo_seq(88_004, 90));

    let cands = [
        mk(1, "H1", &seq_h1),
        mk(2, "H2", &seq_h2),
        mk(3, "P1", &seq_p1),
        mk(4, "P2", &seq_p2),
    ];
    let assigned = assign_pairwise_sw_stratified_folds_detailed(&cands).expect("assign folds");
    assert_eq!(assigned.nterm_sw_edges_added, 1);
    assert_eq!(assigned.fold_ids[2], assigned.fold_ids[3]);
    assert_ne!(assigned.fold_ids[0], assigned.fold_ids[1]);
}

#[test]
fn test_fold_balance_anti_snowballing_fail_closed_guards() {
    use pvault_topo_train::folds::{
        ClassFoldBalanceStats, FoldBalanceReceipt, verify_fold_balance_invariants,
    };
    use std::collections::BTreeMap;

    let mut bad_comp = BTreeMap::new();
    bad_comp.insert(
        "Sec/SPI".to_owned(),
        ClassFoldBalanceStats {
            total: 100,
            max_component_size: 10,
            per_fold: [20, 20, 20, 20, 20],
        },
    );
    assert!(
        verify_fold_balance_invariants(&FoldBalanceReceipt {
            by_topo_class: bad_comp,
            by_loc10_compartment: BTreeMap::new(),
        })
        .is_err()
    );

    let mut bad_floor = BTreeMap::new();
    bad_floor.insert(
        "Cytoplasm".to_owned(),
        ClassFoldBalanceStats {
            total: 100,
            max_component_size: 5,
            per_fold: [11, 22, 22, 22, 23],
        },
    );
    assert!(
        verify_fold_balance_invariants(&FoldBalanceReceipt {
            by_topo_class: BTreeMap::new(),
            by_loc10_compartment: bad_floor,
        })
        .is_err()
    );
}
