//! Wave 2 `RM-145` / `E38` `ProteinMPNN` / `SolubleMPNN` integration unit tests
//! (`INV-MPNN-WAVE2-MMAP-1` .. `INV-MPNN-WAVE2-LANE-ISOLATION-7`).

use super::fixtures::make_minimal_chain_dto;
use crate::chain_eval::mpnn::{ChainMpnnCache, try_evaluate_mpnn_3d_only_fitness_outcome};
use crate::chain_eval::outcomes::CropDecision;
use crate::chain_eval::{CladeEvalOutcome, FitnessEvalOutcome, RescueTrackOutcome};
use crate::diagnostics::{
    AuditDiagnosticCode, AuditSuiteRequestFlags, ChainDiagnosticsInput, OneDDiagnosticsContext,
    OrthologComplexContext, build_single_chain_diagnostics,
};
use crate::{ConstructAuditQuery, VaultAuditExt};
use pvault_3d::ProssRescueSource;
use pvault_3d::mpnn::{
    MAX_MPNN_RESIDUES, MPNN_VOCAB_SIZE, MpnnConfig, MpnnModelKind,
    format::canonical_tensor_lengths, serialize_mpnn_weights,
};
use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
use pvault_core::biophysics::{ConstructCompartmentIntent, ConstructDiagnosticSeverity};
use pvault_core::epistasis::{ConstructFitnessSummary, FitnessSource, MutationalEffectClass};
use pvault_core::types::{
    CanonicalSpan0, P3dChainId, Residue, SequenceTermini, StructureSource, TopologyMode,
};
use pvault_ingest::parse_stockholm_stream;
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_query::service::{
    MpnnModelSet, PROTEIN_MPNN_WEIGHTS_FILENAME, SOLUBLE_MPNN_WEIGHTS_FILENAME, VaultService,
};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{EnsembleResolutionSource, ResolvedSequenceEnsemble3D, StoredEnsemble3D};
use pvault_storage::reader::VaultReader;
use pvault_storage::writer::VaultWriter;
use std::f32::consts::PI;
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

fn write_tiny_pvmpnn(path: &Path, kind: MpnnModelKind) {
    let cfg = MpnnConfig {
        hidden_dim: 16,
        num_enc_layers: 1,
        num_dec_layers: 1,
        k_neighbors: 4,
        num_rbf: 2,
        max_rel_pos: 4,
        pos_emb_dim: 16,
        vocab_size: MPNN_VOCAB_SIZE,
    };
    let lens = canonical_tensor_lengths(cfg);
    let owned: Vec<Vec<f32>> = lens.iter().map(|&n| vec![0.01_f32; n]).collect();
    let refs: Vec<&[f32]> = owned.iter().map(Vec::as_slice).collect();
    let buf = serialize_mpnn_weights(cfg, kind, &refs, "MIT License (test)").expect("serialize");
    std::fs::write(path, buf.as_bytes()).expect("write pvmpnn");
}

fn build_synthetic_p3d(seq: &[Residue], acc: &str) -> PrecomputedCluster3d {
    let deg = PI / 180.0;
    let atoms = synthesize_ideal_backbone(seq, &vec![(-60.0 * deg, -45.0 * deg, PI); seq.len()]);
    let mut frame0 = AnchoredTorsionFrame::from_cartesian(seq, &atoms, None).expect("valid frame");
    frame0.quality_q = vec![92u8; seq.len()];
    PrecomputedCluster3d {
        rep_residues: seq.to_vec(),
        resolved_3d: ResolvedSequenceEnsemble3D {
            source: EnsembleResolutionSource::LinkedStructureVault {
                chain_id: P3dChainId::new(0).expect("cid"),
            },
            structure_source: Some(StructureSource::AlphaFold3),
            license: None,
            chain_residues: seq.to_vec(),
            ensemble: StoredEnsemble3D {
                state0: frame0,
                variant_deltas: Vec::new(),
            },
            states_3di: None,
            span: CanonicalSpan0::from_raw(0, u16::try_from(seq.len()).expect("len")),
            full_chain_len: u16::try_from(seq.len()).ok(),
            termini: SequenceTermini::BOTH_INTACT,
            ref_segments: Vec::new(),
            seqres_n_lead: 0,
            seqres_c_tail: 0,
            mean_plddt: Some(92),
            mean_b_factor: None,
            resolution_angstroms: None,
            primary_accession: Some(acc.to_owned()),
            secondary_accession: None,
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        },
        atoms0: atoms,
    }
}

#[test]
fn rm145_wave2_closed_adt_niche_sizes_and_demand_gating() {
    assert_eq!(core::mem::size_of::<FitnessSource>(), 1);
    assert_eq!(core::mem::size_of::<Option<FitnessSource>>(), 1);
    assert_eq!(core::mem::size_of::<ProssRescueSource>(), 1);
    assert_eq!(core::mem::size_of::<Option<ProssRescueSource>>(), 1);

    let tmp = tempfile::tempdir().expect("tempdir");
    let mpnn_dir = tmp.path().join("mpnn");
    std::fs::create_dir_all(&mpnn_dir).expect("mkdir");
    write_tiny_pvmpnn(
        &mpnn_dir.join(PROTEIN_MPNN_WEIGHTS_FILENAME),
        MpnnModelKind::ProteinMpnn,
    );
    write_tiny_pvmpnn(
        &mpnn_dir.join(SOLUBLE_MPNN_WEIGHTS_FILENAME),
        MpnnModelKind::SolubleMpnn,
    );
    let models = Arc::new(MpnnModelSet::discover_from_dir_strict(&mpnn_dir).expect("mpnn set"));

    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID TinyFam\n",
        "#=GF AC PF99145.1\n",
        "SEQ_00 MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVG\n",
        "SEQ_01 MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVG\n",
        "//\n",
    );
    let vault_path = tmp.path().join("tiny.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).expect("sto");
    writer.finish(&vault_path).expect("finish");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("reader"),
    );
    let svc = VaultService::new(reader).with_mpnn_models(models);

    // Default fast pre-flight (`include_epistasis: false, include_rescue: false`) MUST NOT run
    // MPNN fitness or PROSS rescue (`INV-MPNN-WAVE2-DEMAND-GATE-2`).
    let q = ConstructAuditQuery::new(">q\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVG\n");
    assert!(!q.include_epistasis);
    assert!(!q.include_rescue);
    let rep = svc.audit_construct(&q).expect("default preflight");
    assert!(rep.chains[0].construct_fitness.is_none());
    assert!(rep.chains[0].construct_rescue.is_none());
}

#[test]
fn rm145_wave2_decoupled_mpnn_3d_only_diagnostics_suppress_skipped_and_respect_verdict() {
    let seq: Vec<Residue> = b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVG"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let chain = make_minimal_chain_dto(&seq);

    // 1. Destabilizing buried-core Mpnn3dOnly on CladeEvalOutcome::NoCluster suppresses
    //    EPISTASIS_FITNESS_SKIPPED and emits EVOLUTIONARY_FITNESS_DESTABILIZING.
    let destab_outcome = FitnessEvalOutcome::scored_from_summary(ConstructFitnessSummary {
        mutated_positions: 1,
        delta_e_indep: -4.5,
        delta_e_epistatic: 0.0,
        delta_e_total: -4.5,
        effect_class: Some(MutationalEffectClass::Destabilizing),
        reference_accession: Some("1ABC_A".to_owned()),
        reference_pct_id: 97.5,
        mpnn_3d_delta_e: Some(-3.12),
        fitness_source: Some(FitnessSource::Mpnn3dOnly),
    });
    let diags_destab = build_single_chain_diagnostics(&ChainDiagnosticsInput {
        chain: &chain,
        vault_name: Some("sprot2503"),
        execution_mode: crate::chain_eval::ChainAuditExecutionMode::FullProtein,
        policy: crate::AuditPolicyContext::for_intent(ConstructCompartmentIntent::Cytosolic),
        stoichiometry: crate::chain_eval::ComplexStoichiometryKind::Monomer,
        ortholog_ctx: OrthologComplexContext::MonomerOrHomomer,
        biology: crate::chain_eval::ChainBiologyClass::default(),
        liability_motifs: &[],
        nglyc_sites: &[],
        selenocysteine_positions: &[],
        raw_membrane_n_term_topology: pvault_core::biophysics::MembraneNTermTopology::Indeterminate,
        quaternary_interface_mask: pvault_core::types::FrameMaskRef::empty(),
        post_sp_cys_count: chain.cys_count,
        clade_outcome: &CladeEvalOutcome::NoCluster,
        mpnn_3d_fitness_outcome: Some(&destab_outcome),
        pross_outcome: &RescueTrackOutcome::NotRequested,
        serp_outcome: &RescueTrackOutcome::NotRequested,
        surface_cys_eval: &crate::chain_eval::SurfaceCysEval::Skipped,
        domain_completeness: crate::chain_eval::DomainCompleteness::NotApplicable,
        linker_eval: &crate::chain_eval::LinkerEvalOutcome::Unannotated,
        crop_decision: &CropDecision::NotNeeded,
        raw_has_native_leading_sp: false,
        suite_flags: AuditSuiteRequestFlags::default(),
        is_cropped_slice: false,
        one_d_ctx: OneDDiagnosticsContext::default(),
    });
    assert!(
        !diags_destab
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::EpistasisFitnessSkipped),
        "Decoupled Mpnn3dOnly fitness must suppress EPISTASIS_FITNESS_SKIPPED: {diags_destab:?}"
    );
    assert!(
        diags_destab.iter().any(|d| {
            d.code == AuditDiagnosticCode::EvolutionaryFitnessDestabilizing
                && d.severity == ConstructDiagnosticSeverity::Warning
        }),
        "Destabilizing Mpnn3dOnly fitness must emit Warning EVOLUTIONARY_FITNESS_DESTABILIZING: {diags_destab:?}"
    );

    // 2. Benign unanchored ortholog (`effect_class: None`) NEVER emits Destabilizing Warning!
    let benign_outcome = FitnessEvalOutcome::scored_from_summary(ConstructFitnessSummary {
        mutated_positions: 2,
        delta_e_indep: -2.1,
        delta_e_epistatic: 0.0,
        delta_e_total: -2.1,
        effect_class: None,
        reference_accession: Some("1ABC_A".to_owned()),
        reference_pct_id: 95.0,
        mpnn_3d_delta_e: Some(-1.45),
        fitness_source: Some(FitnessSource::Mpnn3dOnly),
    });
    let diags_benign = build_single_chain_diagnostics(&ChainDiagnosticsInput {
        chain: &chain,
        vault_name: Some("sprot2503"),
        execution_mode: crate::chain_eval::ChainAuditExecutionMode::FullProtein,
        policy: crate::AuditPolicyContext::for_intent(ConstructCompartmentIntent::Cytosolic),
        stoichiometry: crate::chain_eval::ComplexStoichiometryKind::Monomer,
        ortholog_ctx: OrthologComplexContext::MonomerOrHomomer,
        biology: crate::chain_eval::ChainBiologyClass::default(),
        liability_motifs: &[],
        nglyc_sites: &[],
        selenocysteine_positions: &[],
        raw_membrane_n_term_topology: pvault_core::biophysics::MembraneNTermTopology::Indeterminate,
        quaternary_interface_mask: pvault_core::types::FrameMaskRef::empty(),
        post_sp_cys_count: chain.cys_count,
        clade_outcome: &CladeEvalOutcome::NoCluster,
        mpnn_3d_fitness_outcome: Some(&benign_outcome),
        pross_outcome: &RescueTrackOutcome::NotRequested,
        serp_outcome: &RescueTrackOutcome::NotRequested,
        surface_cys_eval: &crate::chain_eval::SurfaceCysEval::Skipped,
        domain_completeness: crate::chain_eval::DomainCompleteness::NotApplicable,
        linker_eval: &crate::chain_eval::LinkerEvalOutcome::Unannotated,
        crop_decision: &CropDecision::NotNeeded,
        raw_has_native_leading_sp: false,
        suite_flags: AuditSuiteRequestFlags::default(),
        is_cropped_slice: false,
        one_d_ctx: OneDDiagnosticsContext::default(),
    });
    assert!(
        !diags_benign
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::EvolutionaryFitnessDestabilizing),
        "Unanchored benign ortholog Mpnn3dOnly must never escalate to Destabilizing: {diags_benign:?}"
    );
}

#[test]
fn rm145_wave2_max_mpnn_residues_guard_and_wt_exact_zero_point() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let mpnn_dir = tmp.path().join("mpnn");
    std::fs::create_dir_all(&mpnn_dir).expect("mkdir");
    write_tiny_pvmpnn(
        &mpnn_dir.join(PROTEIN_MPNN_WEIGHTS_FILENAME),
        MpnnModelKind::ProteinMpnn,
    );
    let models = MpnnModelSet::discover_from_dir_strict(&mpnn_dir).expect("mpnn set");

    // 1. Exact WT against 3D template yields Mpnn3dOnly with exact 0.0 zero-point.
    let seq: Vec<Residue> = b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVG"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let p3d = build_synthetic_p3d(&seq, "1TINY_A");
    let mut cache = ChainMpnnCache::default();
    let outcome = try_evaluate_mpnn_3d_only_fitness_outcome(&seq, &p3d, &models, false, &mut cache)
        .expect("WT Mpnn3dOnly outcome");
    let summary = outcome.scored().expect("WT Mpnn3dOnly summary");
    assert_eq!(summary.fitness_source, Some(FitnessSource::Mpnn3dOnly));
    assert_eq!(summary.mutated_positions, 0);
    assert_eq!(summary.delta_e_total, 0.0);
    assert_eq!(summary.mpnn_3d_delta_e, Some(0.0));

    // 2. Oversized chain (> MAX_MPNN_RESIDUES = 2_048) fails closed to None without panicking.
    let huge_seq = vec![Residue::A; MAX_MPNN_RESIDUES + 1];
    let mut huge_p3d = build_synthetic_p3d(&seq, "1HUGE_A");
    huge_p3d.atoms0 = vec![huge_p3d.atoms0[0]; MAX_MPNN_RESIDUES + 1];
    assert!(
        try_evaluate_mpnn_3d_only_fitness_outcome(&huge_seq, &huge_p3d, &models, false, &mut cache)
            .is_none(),
        "Chains > MAX_MPNN_RESIDUES must cleanly abstain (INV-MPNN-WAVE2-BOUNDED-MEM-3)"
    );
}

#[test]
fn rm145_wave2_r1_cleaved_orphan_dms_frame_parity_truncation_and_singleton_batch_top_defect() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let mpnn_dir = tmp.path().join("mpnn");
    std::fs::create_dir_all(&mpnn_dir).expect("mkdir");
    write_tiny_pvmpnn(
        &mpnn_dir.join(PROTEIN_MPNN_WEIGHTS_FILENAME),
        MpnnModelKind::ProteinMpnn,
    );
    let models = MpnnModelSet::discover_from_dir_strict(&mpnn_dir).expect("mpnn set");

    // 1. Orphan Mpnn3dOnly windowed DMS on a cleaved N-terminal His6-TEV construct must align
    //    `local_start..=local_end` against post-cleavage `frame.cargo_residues` (`INV-DMS-FRAME-PARITY-1`).
    let tag_str = "MGSSHHHHHHSSGENLYFQG"; // 20 aa cleaved leader -> mature starts at expressed pos 21
    let core_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let expressed_str = format!("{tag_str}{core_str}");
    let expressed_res: Vec<Residue> = expressed_str
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let core_res: Vec<Residue> = core_str
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let p3d = build_synthetic_p3d(&core_res, "1ORPH_A");
    let mut handoff = crate::chain_eval::mpnn::PrimaryChainMpnnHandoff {
        primary_3d: Some(Arc::new(p3d)),
        cargo_residues: expressed_res.clone(),
        mpnn_cache: ChainMpnnCache::default(),
    };
    let mut query = ConstructAuditQuery::new(&expressed_str);
    query.dms_span = Some(
        pvault_core::types::ConstructSpan1::from_raw_1based(21, 30).expect("valid expressed span"),
    );
    let dms_frame = crate::chain_eval::DmsConstructFrame {
        expressed_len: expressed_res.len(),
        cargo_span_expressed: Some(
            pvault_core::types::ConstructSpan1::from_raw_1based(
                21,
                u16::try_from(expressed_res.len()).expect("len"),
            )
            .expect("cargo span"),
        ),
        cargo_residues: &core_res,
    };
    let outcome = crate::AuditSvc::<LocalMmapStorage>::evaluate_optional_batch_and_dms(
        crate::chain_eval::BatchDmsResidues {
            batch_ref: Some(&expressed_res),
            dms_frame: Some(dms_frame),
            parent_folded_core_cargo_span: None,
        },
        None,
        None,
        &query,
        false,
        Some(&models),
        Some(&mut handoff),
    )
    .expect("orphan cleaved dms");
    let dms = outcome.dms_window.expect("orphan dms report");
    assert_eq!(dms.fitness_source, Some(FitnessSource::Mpnn3dOnly));
    assert_eq!(dms.window_cols, 10);
    assert!(!dms.top_single_mutants.is_empty());
    for entry in &dms.top_single_mutants {
        let pos1 = usize::from(entry.construct_pos.expect("construct_pos").get());
        assert!(
            (21..=30).contains(&pos1),
            "Cleaved orphan DMS entry must lie in requested expressed span 21..=30, got {pos1}"
        );
        let expected_wt = expressed_res[pos1 - 1].to_char();
        assert_eq!(
            entry.wt_aa, expected_wt,
            "wt_aa at expressed pos {pos1} must match expressed_res[{pos1}-1]='{expected_wt}', got '{}'",
            entry.wt_aa
        );
        assert!(
            entry
                .mutation_code
                .starts_with(&format!("{expected_wt}{pos1}")),
            "mutation_code '{}' must start with '{expected_wt}{pos1}'",
            entry.mutation_code
        );
    }
}

#[test]
fn rm145_wave2_r1_singleton_cluster_mpnn_batch_top_defect_and_terminal_truncation() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let mpnn_dir = tmp.path().join("mpnn");
    std::fs::create_dir_all(&mpnn_dir).expect("mkdir");
    write_tiny_pvmpnn(
        &mpnn_dir.join(PROTEIN_MPNN_WEIGHTS_FILENAME),
        MpnnModelKind::ProteinMpnn,
    );
    let models = MpnnModelSet::discover_from_dir_strict(&mpnn_dir).expect("mpnn set");
    let core_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let core_res: Vec<Residue> = core_str
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let p3d = build_synthetic_p3d(&core_res, "1ORPH_A");

    // 1. Singleton-cluster (`sampled_rows == 1`) `Mpnn3dOnly` batch MUST retain MPNN `top_defect`
    //    and not be overwritten by 1-row MSA `reanchor_parent_anchored_top_defects`.
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID ORPHAN_1ROW\n#=GF AC PF99999\nSINGLE1/1-{} {core_str}\n//\n",
        core_res.len()
    );
    let vault_path = tmp.path().join("singleton.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).expect("parse");
    writer.finish(&vault_path).expect("write");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("open"),
    );
    let svc = VaultService::new(reader).with_mpnn_models(Arc::new(models.clone()));
    let mut del_core_seq = core_str.to_owned();
    del_core_seq.replace_range(15..22, "");
    let batch_seqs = vec![
        format!(">wt\n{core_str}"),
        format!(">del_core\n{del_core_seq}"),
    ];
    let mut batch_query = ConstructAuditQuery::new(core_str);
    batch_query.batch_construct_seqs = Some(&batch_seqs);
    let mut hoisted_1row = svc
        .build_hoisted_epistasis_table(
            pvault_query::reader::ClusterSelector::ById(pvault_core::types::ClusterId::ZERO),
            None,
            16,
            4,
        )
        .expect("1-row hoisted");
    hoisted_1row.sampled_rows = 1;
    let mut b_handoff = crate::chain_eval::mpnn::PrimaryChainMpnnHandoff {
        primary_3d: Some(Arc::new(p3d)),
        cargo_residues: core_res.clone(),
        mpnn_cache: ChainMpnnCache::default(),
    };
    let mut b_outcome = crate::AuditSvc::<LocalMmapStorage>::evaluate_optional_batch_and_dms(
        crate::chain_eval::BatchDmsResidues {
            batch_ref: Some(&core_res),
            dms_frame: None,
            parent_folded_core_cargo_span: None,
        },
        Some(&hoisted_1row),
        None,
        &batch_query,
        false,
        Some(&models),
        Some(&mut b_handoff),
    )
    .expect("1-row mpnn batch");
    let entries = b_outcome.batch_leaderboard.as_mut().expect("leaderboard");
    assert!(
        entries
            .iter()
            .all(|e| e.fitness_source == Some(FitnessSource::Mpnn3dOnly))
    );
    let del_before = entries
        .iter()
        .find(|e| e.construct_label == "del_core")
        .expect("del_core")
        .top_defect
        .clone();
    assert!(
        del_before == "del(16..=22)" || del_before == "del_core(16..=22)",
        "Expected MPNN deletion top_defect before reanchor, got '{del_before}'"
    );
    crate::reanchor_parent_anchored_top_defects(
        &hoisted_1row,
        Some(&core_res),
        None,
        &batch_seqs,
        entries,
    );
    let del_after = &entries
        .iter()
        .find(|e| e.construct_label == "del_core")
        .expect("del_core")
        .top_defect;
    assert_eq!(
        del_after, &del_before,
        "reanchor_parent_anchored_top_defects must never overwrite Mpnn3dOnly top_defect"
    );
}

#[test]
fn rm145_wave2_r1_explicit_anchor_terminal_truncation_scores_destabilizing() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let mpnn_dir = tmp.path().join("mpnn");
    std::fs::create_dir_all(&mpnn_dir).expect("mkdir");
    write_tiny_pvmpnn(
        &mpnn_dir.join(PROTEIN_MPNN_WEIGHTS_FILENAME),
        MpnnModelKind::ProteinMpnn,
    );
    let models = MpnnModelSet::discover_from_dir_strict(&mpnn_dir).expect("mpnn set");

    // Explicit-anchor terminal truncation of a `.p3d` core must NOT be forced to NearlyNeutral.
    let long_str =
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALE";
    let long_res: Vec<Residue> = long_str
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let long_p3d = build_synthetic_p3d(&long_res, "1LONG_A");
    let trunc_res = &long_res[..long_res.len() - 18];
    let mut cache = ChainMpnnCache::default();
    let trunc_outcome =
        try_evaluate_mpnn_3d_only_fitness_outcome(trunc_res, &long_p3d, &models, true, &mut cache)
            .expect("trunc outcome");
    let trunc_summary = trunc_outcome.scored().expect("trunc summary");
    assert!(
        trunc_summary.delta_e_total < -1.0,
        "Explicit-anchor terminal truncation must score negative, got {}",
        trunc_summary.delta_e_total
    );
    assert_eq!(
        trunc_summary.effect_class,
        Some(MutationalEffectClass::Destabilizing)
    );
}
