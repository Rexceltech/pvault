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
        intent: ConstructCompartmentIntent::Cytosolic,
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
        intent: ConstructCompartmentIntent::Cytosolic,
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
