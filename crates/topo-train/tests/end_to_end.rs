//! End-to-end and unit invariant verification suite for `pvault-topo-train` (`RM-176` Phase 0B).
#![expect(
    clippy::expect_used,
    reason = "integration tests assert invariants via expect"
)]

use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_core::epistasis::FLAT_MSA_GAP_BYTE;
use pvault_core::types::{
    CanonicalSpan0, DeltaOp, EntropyBin, ExperimentalResolution, RawRefSeqSegment, Residue,
    SequenceDelta, StructureSource, TaxId, TopologyMode,
};
use pvault_storage::p3d::format::P3dChainInput;
use pvault_storage::p3d::writer::StructureVaultWriter;
use pvault_storage::taxonomy::{TaxPvtaxBuilder, TaxonomyInputSource};
use pvault_storage::writer::{IngestCluster, IngestMember, VaultWriter};
use pvault_topo_train::crf_labels::{
    CrfMaskBuildSpec, SortingPrefixSpec, Span1Based, build_crf_label_masks,
    verify_label_mask_satisfiable,
};
use pvault_topo_train::features_3d::{
    evaluate_chain_slab, extract_strict_full_length_afdb_features,
};
use pvault_topo_train::features_msa::summarize_flat_msa;
use pvault_topo_train::folds::{FoldCandidateKey, assign_cluster_stratified_folds};
use pvault_topo_train::quarantine::QuarantineIndex;
use pvault_topo_train::shard_io::{
    ExtractedProteinItem, PvtshdShardBuilder, PvtshdShardView, StagedShardSet, TopoTrainManifest,
    verify_staged_shards_zero_leakage,
};
use pvault_topo_train::types::{
    CanonicalClusterKey, CoarseTaxonomy, LabelSourceTier, MSA_PROFILE_CHANNELS, MsaExtractMode,
    N_TERM_INTACT_WINDOW_AA, RawTopoRecord, STRUCT_3D_CHANNELS, SlabSourceKind, TopoProteinClass,
    col_flags, crf_state, presence_flags,
};
use pvault_topo_train::uniprot_tsv::{
    CandidateParseStats, FtEvidenceTier, ParsedIntramemFt, ParsedTopoDomFt, TopoDomSide,
    has_twin_arginine_motif, is_pure_gold269_soluble_negative, matches_canonical_lipobox,
    parse_sorting_tm_tsv,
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
                evidence: FtEvidenceTier::NonRule,
            },
            ParsedTopoDomFt {
                start_1based: 57,
                end_1based: 120,
                side: TopoDomSide::Inside,
                evidence: FtEvidenceTier::NonRule,
            },
        ],
        intramems: &[ParsedIntramemFt {
            start_1based: 70,
            end_1based: 85,
            evidence: FtEvidenceTier::NonRule,
        }],
        slab_observed: None,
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
    });
    items.push(FoldCandidateKey {
        cluster_key: CanonicalClusterKey::UniRef30(500),
        u30_cid: Some(500),
        sprot_cid: Some(10_001), // shares sprot_cid with cid=1
        seq_hash64: 999_999,
        primary_class: TopoProteinClass::AlphaTm,
        label_tier: LabelSourceTier::SilverNonRule,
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
            slab_energy: 0.0,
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
    let seq_q_acc = make_seq("MKKDEKRSQVVVAAALLLKKK", 82);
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
    fs::write(&exc_tsv, "Entry\tSequence\nQ9ACC1\tMKKDEKRSQVVVAAALLLKKK\n").expect("write exc tsv");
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
        "with open(sys.argv[2], 'rb') as f:\n",
        "    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)\n",
        "    assert mm[:8] == b'PVTSHD01'\n",
        "    secs = {sec['name']: sec for sec in s['sections']}\n",
        "    aa = np.frombuffer(mm, dtype=np.uint8, count=s['total_residues'], offset=secs['aa_u8']['offset'])\n",
        "    lm = np.frombuffer(mm, dtype=np.uint16, count=s['total_residues'], offset=secs['label_mask_u16']['offset'])\n",
        "    msa = np.frombuffer(mm, dtype=np.float32, count=s['total_residues']*22, offset=secs['msa_profile_f32']['offset']).reshape(-1, 22)\n",
        "    s3d = np.frombuffer(mm, dtype=np.float32, count=s['total_residues']*6, offset=secs['struct_3d_f32']['offset']).reshape(-1, 6)\n",
        "    assert aa.shape == (s['total_residues'],)\n",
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
