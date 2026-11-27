//! PR 3 regression suite:
//! - Requirement 1 (`RW-5`): unified `FitnessEvalOutcome`, closed `ReferenceAnchor` (compile-time
//!   impossibility of `"cluster centroid"` / `"Hopf et al., 2017"` on `Mpnn3dOnly`), and `0.0000 FPR`
//!   for intact WT eGFP vs. engineered mutant crystal `6L27_A`.
//! - Requirement 2 (`RW-2`): 3-part WT-guarded unanchored active-site/cofactor knockout escalation
//!   to `ERROR: ULTRACONSERVED_VIOLATION` + non-contradictory `EPISTASIS_FITNESS_SKIPPED` prose.
//! - Requirement 3: polymorphic `parent` ingress (vault acc, `.p3d` acc, raw AA, FASTA, heteromer,
//!   heterotagged homomer broadcast, fail-closed validation, KRAS `G12D+Q61H` vs. 8-mut crystal,
//!   cropped mutant vs. full-length parent, full-length query vs. cropped `.p3d` parent, exact
//!   vault member vs. self/distinct parent, multi-domain chimera, raw-seq `parent` + batch/DMS).
//! - Requirement 4 (`RW-13`): deletion-only / mixed / substitution-only conservation prose +
//!   `2RH1_A` interior micro-island stripping in `domain_cover.rs`.
//! - Requirement 5: Stage-5 Coherence Firewall Rule 31 (`Mpnn3dOnlyClusterCentroidProse`).

use super::fixtures::{cpos, cspan, make_minimal_chain_dto};
use crate::chain_eval::mpnn::{
    ChainMpnnCache, Mpnn3dOnlyEvalInput, try_evaluate_mpnn_3d_only_fitness_outcome,
};
use crate::chain_eval::outcomes::CropDecision;
use crate::chain_eval::{
    AlignedQueryBlock, CladeEvalOutcome, FitnessEvalOutcome, ReferenceAnchor, RescueTrackOutcome,
    strip_micro_islands_fixed_point,
};
use crate::coherence::{CoherenceViolationKind, check_report_coherence};
use crate::diagnostics::{
    AuditDiagnosticCode, AuditSuiteRequestFlags, ChainDiagnosticsInput, OneDDiagnosticsContext,
    OrthologComplexContext, build_single_chain_diagnostics,
};
use crate::dto::{
    AuditIssueDto, AuditIssueSeverity, AuditTargetKind, ConstructColumnViolationDto,
    ConstructDefectKind, EpistasisResolutionInput, PostCropDeltaDto, ResolvedParentChain,
    ResolvedParentSource, SkippedCheckDto,
};
use crate::{ConstructAuditDefaults, ConstructAuditQuery, VaultAuditExt};
use pvault_3d::mpnn::{
    MPNN_VOCAB_SIZE, MpnnConfig, MpnnModelKind, format::canonical_tensor_lengths,
    serialize_mpnn_weights,
};
use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_core::biophysics::{ConstructCompartmentIntent, ConstructPreFlightStatus};
use pvault_core::epistasis::{
    ConstructFitnessSummary, FitnessScope, FitnessSource, MutationalEffectClass,
};
use pvault_core::types::{
    CanonicalSpan0, CentroidCol1, CofactorCode, ExperimentalResolution, P3dChainId, Residue,
    SequenceTermini, StructureSource, TaxId, TopologyMode,
};
use pvault_ingest::parse_stockholm_stream;
use pvault_query::reader::ViolationSeverityTier;
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_query::service::{MpnnModelSet, PROTEIN_MPNN_WEIGHTS_FILENAME, VaultService};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{
    EnsembleResolutionSource, LocalP3dMmapStorage, P3dChainInput, ResolvedSequenceEnsemble3D,
    StoredEnsemble3D, StructureVaultReader, StructureVaultWriter,
};
use pvault_storage::reader::VaultReader;
use pvault_storage::writer::VaultWriter;
use std::f32::consts::PI;
use std::fmt::Write as _;
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

fn parse_res(s: &str) -> Vec<Residue> {
    s.bytes()
        .map(|b| Residue::from_ascii(b).expect("valid AA"))
        .collect()
}

fn write_tiny_mpnn_model(dir: &Path) -> Arc<MpnnModelSet> {
    let mpnn_dir = dir.join("mpnn");
    std::fs::create_dir_all(&mpnn_dir).expect("mkdir mpnn");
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
    let buf = serialize_mpnn_weights(cfg, MpnnModelKind::ProteinMpnn, &refs, "MIT License (test)")
        .expect("serialize pvmpnn");
    std::fs::write(mpnn_dir.join(PROTEIN_MPNN_WEIGHTS_FILENAME), buf.as_bytes())
        .expect("write pvmpnn");
    Arc::new(MpnnModelSet::discover_from_dir_strict(&mpnn_dir).expect("discover mpnn"))
}

fn build_synthetic_p3d(seq: &[Residue], acc: &str) -> PrecomputedCluster3d {
    let deg = PI / 180.0;
    let atoms = synthesize_ideal_backbone(seq, &vec![(-60.0 * deg, -45.0 * deg, PI); seq.len()]);
    let mut frame0 = AnchoredTorsionFrame::from_cartesian(seq, &atoms, None).expect("frame");
    frame0.quality_q = vec![92u8; seq.len()];
    PrecomputedCluster3d {
        rep_residues: seq.to_vec(),
        resolved_3d: ResolvedSequenceEnsemble3D {
            source: EnsembleResolutionSource::LinkedStructureVault {
                chain_id: P3dChainId::new(0).expect("cid"),
            },
            structure_source: Some(StructureSource::WwPdb),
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
            mean_plddt: None,
            mean_b_factor: Some(18.0),
            resolution_angstroms: Some(1.8),
            primary_accession: Some(acc.to_owned()),
            secondary_accession: None,
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        },
        atoms0: atoms,
    }
}

fn make_diverse_seq(len: usize, seed: u64) -> String {
    const ALPH: &[u8] = b"ACDEFGHIKLMNPQRSTVWY";
    let mut out = String::with_capacity(len);
    for i in 0..len {
        let mix = (seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .rotate_left(19);
        let idx = usize::try_from(mix % 20).unwrap_or(0);
        out.push(ALPH[idx] as char);
    }
    out
}

fn build_deep_stockholm_with_members(
    fam_id: &str,
    fam_ac: &str,
    centroid: &str,
    named_members: &[(&str, &str)],
    n_homologs: usize,
) -> String {
    const ALPH: &[u8] = b"ADEFGHIKLMNPQRSTVWY";
    let mut sto = format!("# STOCKHOLM 1.0\n#=GF ID {fam_id}\n#=GF AC {fam_ac}\n");
    let _ = writeln!(sto, "{fam_id}_CENTROID {centroid}");
    for &(acc, seq) in named_members {
        let _ = writeln!(sto, "{acc} {seq}");
    }
    let bytes = centroid.as_bytes();
    for h in 0..n_homologs {
        let mut row = bytes.to_vec();
        // Diversify ~30% of non-conserved positions so pairwise identity sits below the 80% Meff
        // clustering cutoff (`Neff >> 5`) while preserving conserved functional columns (30, 33, 35, 38, 45).
        for p in (4..row.len()).step_by(3) {
            if matches!(p, 30 | 33 | 35 | 38 | 45) {
                continue;
            }
            let idx = (h * 5 + p * 7) % ALPH.len();
            row[p] = ALPH[idx];
        }
        let s = std::str::from_utf8(&row).expect("utf8");
        let _ = writeln!(sto, "{fam_id}_H{h:02}/1-{} {s}", row.len());
    }
    sto.push_str("//\n");
    sto
}

fn build_vault_and_p3d(
    dir: &Path,
    sto: &str,
    p3d_chains: Vec<P3dChainInput>,
    mpnn_models: Option<Arc<MpnnModelSet>>,
) -> VaultService<LocalMmapStorage> {
    let vault_path = dir.join("pr3.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).expect("sto");
    writer.finish(&vault_path).expect("finish vault");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap")).expect("open"),
    );
    let mut svc = VaultService::new(reader);
    if !p3d_chains.is_empty() {
        let p3d_path = dir.join("pr3.p3d");
        let mut pw = StructureVaultWriter::new();
        for ch in p3d_chains {
            pw.add_chain(ch).expect("add p3d chain");
        }
        pw.finish(&p3d_path).expect("finish p3d");
        let p3d_reader = Arc::new(
            StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("p3d mmap"))
                .expect("open p3d"),
        );
        svc = svc.with_structure_vault(p3d_reader);
    }
    if let Some(m) = mpnn_models {
        svc = svc.with_mpnn_models(m);
    }
    svc
}

fn make_p3d_chain_input(
    acc: &str,
    secondary: Option<&str>,
    seq: &[Residue],
    cofactors: Vec<CofactorCode>,
    contact_positions: Vec<u16>,
) -> P3dChainInput {
    let deg = PI / 180.0;
    let atoms = synthesize_ideal_backbone(seq, &vec![(-60.0 * deg, -45.0 * deg, PI); seq.len()]);
    let mut frame = AnchoredTorsionFrame::from_cartesian(seq, &atoms, None).expect("frame");
    frame.quality_q = vec![92u8; seq.len()];
    P3dChainInput {
        accession: acc.to_owned(),
        secondary_accession: secondary.map(str::to_owned),
        description: format!("Synthetic 3D template {acc}"),
        tax_id: TaxId::new(9606),
        residues: seq.to_vec(),
        span: CanonicalSpan0::from_raw(0, u16::try_from(seq.len()).expect("len")).expect("span"),
        resolution: ExperimentalResolution::from_angstroms(1.8),
        source: StructureSource::WwPdb,
        col0_quality_q: 92,
        col1_worst_quality_q: 88,
        states_3di: extract_3di_sequence(&atoms),
        state0_frame: frame,
        variants: Vec::new(),
        bound_cofactors: cofactors,
        cofactor_contact_positions: contact_positions,
    }
}

fn run_diags(
    chain: &crate::ChainViabilityDto,
    clade_outcome: &CladeEvalOutcome,
    fitness_outcome: &FitnessEvalOutcome,
) -> Vec<crate::ConstructDiagnosticItemDto> {
    build_single_chain_diagnostics(&ChainDiagnosticsInput {
        chain,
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
        clade_outcome,
        fitness_outcome,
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
    })
}

// ============================================================================
// Requirement 1 (RW-5): Unified FitnessEvalOutcome, Closed ReferenceAnchor,
// Mpnn3dOnly Prose & WT eGFP 0.0000 FPR vs. Mutant Crystal 6L27_A
// ============================================================================

#[test]
fn pr3_req1_mpnn_3d_only_structure_template_anchor_prose_and_wt_egfp_zero_fpr() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let models = write_tiny_mpnn_model(tmp.path());

    // Synthetic 90-aa WT eGFP vs. 6L27_A engineered mutant crystal carrying 4 buried crystal mutations.
    let wt_egfp_str = make_diverse_seq(90, 76);
    let wt_egfp = parse_res(&wt_egfp_str);
    let mut crystal_6l27 = wt_egfp.clone();
    for pos in [15, 30, 45, 60] {
        crystal_6l27[pos] = if crystal_6l27[pos] == Residue::W {
            Residue::G
        } else {
            Residue::W
        };
    }
    let p3d_6l27 = build_synthetic_p3d(&crystal_6l27, "6L27_A");
    let mut cache = ChainMpnnCache::default();

    // 1. Unanchored intact WT eGFP vs. engineered mutant crystal 6L27_A:
    //    MUST abstain (`AbstainedUnanchoredOrtholog`) with `ReferenceAnchor::StructureTemplate`
    //    and emit ZERO `EVOLUTIONARY_FITNESS_DESTABILIZING` warnings (`wt_destabilizing_fpr == 0.0`).
    let outcome = try_evaluate_mpnn_3d_only_fitness_outcome(
        &Mpnn3dOnlyEvalInput {
            mature_residues: &wt_egfp,
            mature_start_offset0: 0,
            p3d: &p3d_6l27,
            mpnn_models: &models,
            explicit_cluster_selector: false,
            explicit_parent: None,
        },
        &mut cache,
    )
    .expect("unanchored WT eGFP outcome");
    assert!(
        matches!(
            outcome,
            FitnessEvalOutcome::AbstainedUnanchoredOrtholog {
                reference: ReferenceAnchor::StructureTemplate {
                    template_acc: Some(ref acc),
                    explicit_cluster: false,
                },
                ..
            } if acc == "6L27_A"
        ),
        "Unanchored WT eGFP vs mutant crystal 6L27_A must yield AbstainedUnanchoredOrtholog(StructureTemplate): {outcome:?}"
    );
    let chain = make_minimal_chain_dto(&wt_egfp);
    let diags = run_diags(&chain, &CladeEvalOutcome::NoCluster, &outcome);
    assert!(
        !diags
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::EvolutionaryFitnessDestabilizing),
        "WT eGFP vs mutant crystal 6L27_A must emit ZERO EVOLUTIONARY_FITNESS_DESTABILIZING warnings: {diags:?}"
    );
    let skip_diag = diags
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::EpistasisFitnessSkipped)
        .expect("EPISTASIS_FITNESS_SKIPPED");
    assert!(
        skip_diag.message.contains("3D template '6L27_A'")
            && !skip_diag.message.contains("cluster centroid")
            && !skip_diag.message.contains("Hopf et al., 2017"),
        "Mpnn3dOnly skip prose must cite 3D template (never cluster centroid / Hopf): {}",
        skip_diag.message
    );

    // 2. Destabilizing Mpnn3dOnly warning with StructureTemplate cites ProteinMPNN + 3D template.
    let destab = FitnessEvalOutcome::scored_from_summary_with_anchor(
        ConstructFitnessSummary {
            mutated_positions: 2,
            delta_e_indep: -5.4,
            delta_e_total: -5.4,
            effect_class: Some(MutationalEffectClass::Destabilizing),
            reference_accession: Some("6L27_A".to_owned()),
            reference_pct_id: 97.8,
            mpnn_3d_delta_e: Some(-5.4),
            fitness_source: Some(FitnessSource::Mpnn3dOnly),
            ..ConstructFitnessSummary::default()
        },
        ReferenceAnchor::StructureTemplate {
            template_acc: Some("6L27_A".to_owned()),
            explicit_cluster: true,
        },
    );
    let destab_diags = run_diags(&chain, &CladeEvalOutcome::NoCluster, &destab);
    let warn = destab_diags
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::EvolutionaryFitnessDestabilizing)
        .expect("EVOLUTIONARY_FITNESS_DESTABILIZING");
    assert!(
        warn.message.contains("3D template '6L27_A'")
            && warn.message.contains("Dauparas et al., 2022; ProteinMPNN")
            && !warn.message.contains("cluster centroid")
            && !warn.message.contains("Hopf et al., 2017"),
        "Mpnn3dOnly destabilizing warning must cite 3D template + ProteinMPNN: {}",
        warn.message
    );
}

#[test]
fn pr3_req1_mpnn_3d_only_explicit_parent_cropped_insertion_and_unmodeled_fail_closed() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let models = write_tiny_mpnn_model(tmp.path());

    let full_parent_str = make_diverse_seq(120, 101);
    let full_parent = parse_res(&full_parent_str);
    let parent_obj = ResolvedParentChain {
        label: "P01116".to_owned(),
        source: ResolvedParentSource::RawSequence {
            label: "P01116".to_owned(),
        },
        residues: full_parent.clone(),
    };
    // Engineered crystal `9C3N_A` covers the 80-aa cropped core [20..100] with 5 crystal mutations.
    let mut crystal = full_parent[20..100].to_vec();
    for pos in [5, 15, 25, 35, 45] {
        crystal[pos] = if crystal[pos] == Residue::A {
            Residue::L
        } else {
            Residue::A
        };
    }
    let p3d_9c3n = build_synthetic_p3d(&crystal, "9C3N_A");
    let mut cache = ChainMpnnCache::default();

    // 1. Cropped WT domain [20..100] vs. full-length parent `P01116` on mutant crystal `9C3N_A`:
    //    0 query-vs-parent mutations -> exact ΔE = 0.00, NearlyNeutral, ExplicitParent anchor!
    let cropped_wt = &full_parent[20..100];
    let wt_out = try_evaluate_mpnn_3d_only_fitness_outcome(
        &Mpnn3dOnlyEvalInput {
            mature_residues: cropped_wt,
            mature_start_offset0: 0,
            p3d: &p3d_9c3n,
            mpnn_models: &models,
            explicit_cluster_selector: false,
            explicit_parent: Some(&parent_obj),
        },
        &mut cache,
    )
    .expect("cropped WT explicit parent");
    let wt_sum = wt_out.scored().expect("WT scored");
    assert_eq!(wt_sum.mutated_positions, 0);
    assert_eq!(wt_sum.delta_e_total, 0.0);
    assert_eq!(
        wt_sum.effect_class,
        Some(MutationalEffectClass::NearlyNeutral)
    );
    assert_eq!(wt_sum.reference_accession.as_deref(), Some("P01116"));

    // 2. Cropped mutant (2 point mutations vs parent, crystal has 5 other mutations):
    //    scores strictly `mutated_positions == 2` and cites ProteinMPNN + parent 'P01116'.
    let mut cropped_mut = cropped_wt.to_vec();
    cropped_mut[10] = if cropped_mut[10] == Residue::P {
        Residue::W
    } else {
        Residue::P
    };
    cropped_mut[50] = if cropped_mut[50] == Residue::P {
        Residue::W
    } else {
        Residue::P
    };
    let mut_out = try_evaluate_mpnn_3d_only_fitness_outcome(
        &Mpnn3dOnlyEvalInput {
            mature_residues: &cropped_mut,
            mature_start_offset0: 0,
            p3d: &p3d_9c3n,
            mpnn_models: &models,
            explicit_cluster_selector: false,
            explicit_parent: Some(&parent_obj),
        },
        &mut cache,
    )
    .expect("cropped mut explicit parent");
    let mut_sum = mut_out.scored().expect("mut scored");
    assert_eq!(mut_sum.mutated_positions, 2);
    assert_eq!(mut_sum.reference_accession.as_deref(), Some("P01116"));
    assert_eq!(mut_sum.fitness_source, Some(FitnessSource::Mpnn3dOnly));
    // Verify parent-anchored MPNN prose uses ProteinMPNN + parent label (never cluster centroid/Hopf).
    assert_parent_mpnn_destab_prose(&cropped_mut, mut_sum);
    assert_mpnn_explicit_parent_insertion_and_unmodeled_fail_closed(
        &full_parent,
        cropped_wt,
        &p3d_9c3n,
        &models,
        &parent_obj,
        &mut cache,
    );
}

fn assert_parent_mpnn_destab_prose(cropped_mut: &[Residue], mut_sum: &ConstructFitnessSummary) {
    let mut fake_destab = mut_sum.clone();
    fake_destab.delta_e_total = -4.2;
    fake_destab.effect_class = Some(MutationalEffectClass::Destabilizing);
    let destab_outcome = FitnessEvalOutcome::scored_from_summary_with_anchor(
        fake_destab,
        ReferenceAnchor::ExplicitParent {
            label: "P01116".to_owned(),
        },
    );
    let diags = run_diags(
        &make_minimal_chain_dto(cropped_mut),
        &CladeEvalOutcome::NoCluster,
        &destab_outcome,
    );
    let warn = diags
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::EvolutionaryFitnessDestabilizing)
        .expect("destab warn");
    assert!(
        warn.message
            .contains("Parent-anchored 3D structural fitness")
            && warn.message.contains("parent 'P01116'")
            && warn.message.contains("Dauparas et al., 2022; ProteinMPNN")
            && !warn.message.contains("cluster centroid")
            && !warn.message.contains("Hopf et al., 2017"),
        "Unexpected parent-anchored MPNN prose: {}",
        warn.message
    );
}

fn assert_mpnn_explicit_parent_insertion_and_unmodeled_fail_closed(
    full_parent: &[Residue],
    cropped_wt: &[Residue],
    p3d_9c3n: &PrecomputedCluster3d,
    models: &MpnnModelSet,
    parent_obj: &ResolvedParentChain,
    cache: &mut ChainMpnnCache,
) {
    let mut inserted = cropped_wt.to_vec();
    inserted.splice(40..40, [Residue::G, Residue::S, Residue::G]);
    let ins_out = try_evaluate_mpnn_3d_only_fitness_outcome(
        &Mpnn3dOnlyEvalInput {
            mature_residues: &inserted,
            mature_start_offset0: 0,
            p3d: p3d_9c3n,
            mpnn_models: models,
            explicit_cluster_selector: false,
            explicit_parent: Some(parent_obj),
        },
        cache,
    )
    .expect("internal insertion must score monotonically instead of failing closed");
    let ins_sum = ins_out.scored().expect("ins scored");
    assert!(
        ins_sum.delta_e_total < 0.0,
        "Modeled-backbone internal insertion must score ΔE < 0, got {}",
        ins_sum.delta_e_total
    );

    let mut tail_only_mut = full_parent.to_vec();
    tail_only_mut[5] = if tail_only_mut[5] == Residue::W {
        Residue::G
    } else {
        Residue::W
    };
    let tail_out = try_evaluate_mpnn_3d_only_fitness_outcome(
        &Mpnn3dOnlyEvalInput {
            mature_residues: &tail_only_mut,
            mature_start_offset0: 0,
            p3d: p3d_9c3n,
            mpnn_models: models,
            explicit_cluster_selector: false,
            explicit_parent: Some(parent_obj),
        },
        cache,
    );
    assert!(
        tail_out.is_none(),
        "Unmodeled-only query-vs-parent mutation must fail closed to None (not false-green 0.00): {tail_out:?}"
    );
}

// ============================================================================
// Requirement 2 (RW-2): End-to-End Unanchored Active-Site Knockout Escalation
// & Non-Contradictory EPISTASIS_FITNESS_SKIPPED Prose
// ============================================================================

#[test]
fn pr3_req2_end_to_end_unanchored_cofactor_knockout_escalates_without_self_contradiction() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // 100-aa WT protein with 100%-conserved 4-ligand 3D Zn2+ sphere (C30, H33, C35, C38).
    let mut wt_bytes = make_diverse_seq(100, 62).into_bytes();
    wt_bytes[30] = b'C';
    wt_bytes[33] = b'H';
    wt_bytes[35] = b'C';
    wt_bytes[38] = b'C';
    let wt_str = String::from_utf8(wt_bytes).expect("utf8");
    let wt_res = parse_res(&wt_str);
    let sto = build_deep_stockholm_with_members(
        "P53_FAM",
        "PF00870.1",
        &wt_str,
        &[("P04637", &wt_str)],
        24,
    );
    let p3d_chain = make_p3d_chain_input(
        "P53_FAM_CENTROID",
        Some("P04637"),
        &wt_res,
        vec![CofactorCode::from_ascii_trimmed("ZN").expect("zn")],
        vec![30, 33, 35, 38],
    );
    let svc = build_vault_and_p3d(tmp.path(), &sto, vec![p3d_chain], None);

    // 1. TP: Unanchored cropped p53 DBD R175H+C242S analog (`15..85` = 70 aa, C35->S + 1 sub -> 97.1% aligned-span ID).
    let mut cropped_bytes = wt_str.as_bytes()[15..85].to_vec();
    cropped_bytes[20] = b'S'; // col 35 -> S (cofactor Zn2+ ligand knockout)
    cropped_bytes[5] = b'H';
    let cropped_mut = String::from_utf8(cropped_bytes).expect("utf8");
    let mut q = ConstructAuditQuery::new(&cropped_mut);
    q.include_epistasis = true;
    let rep = svc.audit_construct(&q).expect("audit cropped p53");
    assert_eq!(
        rep.status,
        ConstructPreFlightStatus::Error,
        "Expected Error on unanchored cropped active-site/cofactor knockout; template={:?}, violations={:?}, issues={:?}",
        rep.chains[0].primary_template,
        rep.chains[0].violations,
        rep.issues
    );
    assert!(
        rep.issues.iter().any(|d| {
            d.code == AuditDiagnosticCode::UltraconservedViolation
                && d.severity == AuditIssueSeverity::Error
        }),
        "Unanchored cropped active-site/cofactor knockout must emit ERROR ULTRACONSERVED_VIOLATION: {:?}",
        rep.issues
    );
    // Verify accompanying EPISTASIS_FITNESS_SKIPPED (if present) does NOT self-contradict and mentions --parent.
    if let Some(skip) = rep
        .checks
        .skipped
        .iter()
        .find(|s| s.code == AuditDiagnosticCode::EpistasisFitnessSkipped)
    {
        assert!(
            !skip
                .reason
                .contains("without confirmed active-site or buried-core defect"),
            "EPISTASIS_FITNESS_SKIPPED must NOT self-contradict when active-site violation was confirmed: {}",
            skip.reason
        );
        assert!(
            skip.reason.contains("--parent") || skip.reason.contains("parent"),
            "EPISTASIS_FITNESS_SKIPPED should suggest --parent: {}",
            skip.reason
        );
    }

    // 2. TN: Exact WT vault member -> 0 ULTRACONSERVED_VIOLATION errors.
    let rep_wt = svc
        .audit_construct(&ConstructAuditQuery::new(&wt_str))
        .expect("audit WT");
    assert!(
        !rep_wt
            .issues
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::UltraconservedViolation),
        "Exact WT vault member must not emit ULTRACONSERVED_VIOLATION"
    );

    // 3. TN: Natural diverged pseudoenzyme (~65% aligned-span ID carrying C35->S) -> 0 ERRORs.
    let mut pseudo_bytes = wt_str.as_bytes().to_vec();
    pseudo_bytes[35] = b'S';
    for p in (0..100).step_by(3) {
        if p != 35 {
            pseudo_bytes[p] = if pseudo_bytes[p] == b'G' { b'A' } else { b'G' };
        }
    }
    let pseudo_str = String::from_utf8(pseudo_bytes).expect("utf8");
    let rep_pseudo = svc
        .audit_construct(&ConstructAuditQuery::new(&pseudo_str))
        .expect("audit pseudoenzyme");
    assert!(
        !rep_pseudo
            .issues
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::UltraconservedViolation),
        "Natural diverged pseudoenzyme (~65% ID) must NEVER escalate to ERROR: {:?}",
        rep_pseudo.issues
    );
}

// ============================================================================
// Requirement 3: Polymorphic `parent` Ingress, Resolution, Fail-Closed Checks,
// KRAS vs. 8-Mut Crystal, Cropped/Full-Length Symmetry, Multi-Domain & Batch/DMS
// ============================================================================

#[test]
fn pr3_req3_polymorphic_parent_modes_validation_and_auto_epistasis_defaults() {
    // 1. ConstructAuditDefaults::resolve_include_epistasis auto-enables on has_explicit_parent
    //    while honoring explicit Some(false).
    assert!(ConstructAuditDefaults::resolve_include_epistasis(
        EpistasisResolutionInput {
            explicit_include_epistasis: None,
            target: AuditTargetKind::Sequence,
            has_explicit_max_active_cols: false,
            has_explicit_parent: true,
        }
    ));
    assert!(!ConstructAuditDefaults::resolve_include_epistasis(
        EpistasisResolutionInput {
            explicit_include_epistasis: Some(false),
            target: AuditTargetKind::Sequence,
            has_explicit_max_active_cols: false,
            has_explicit_parent: true,
        }
    ));

    let tmp = tempfile::tempdir().expect("tempdir");
    let wt_a = make_diverse_seq(90, 11);
    let wt_b = make_diverse_seq(90, 22);
    let mut mut_a_bytes = wt_a.as_bytes().to_vec();
    mut_a_bytes[11] = if mut_a_bytes[11] == b'D' { b'K' } else { b'D' };
    mut_a_bytes[60] = if mut_a_bytes[60] == b'H' { b'W' } else { b'H' };
    let mut_a = String::from_utf8(mut_a_bytes).expect("utf8");

    // Crystal `9C3N_A` differs from WT `P01116` at 8 other positions!
    let mut crystal_bytes = wt_a.as_bytes().to_vec();
    for p in [3, 18, 27, 34, 42, 51, 68, 79] {
        crystal_bytes[p] = if crystal_bytes[p] == b'A' { b'V' } else { b'A' };
    }
    let crystal_res = parse_res(std::str::from_utf8(&crystal_bytes).expect("utf8"));

    let sto = format!(
        "{}{}",
        build_deep_stockholm_with_members("KRAS_FAM", "PF00071.1", &wt_a, &[("P01116", &wt_a)], 24),
        build_deep_stockholm_with_members(
            "PARTNER_FAM",
            "PF00072.1",
            &wt_b,
            &[("P02222", &wt_b)],
            24
        ),
    );
    let p3d_9c3n = make_p3d_chain_input("9C3N_A", None, &crystal_res, Vec::new(), Vec::new());
    let p3d_6lu7 = make_p3d_chain_input("6LU7_A", None, &parse_res(&wt_a), Vec::new(), Vec::new());
    let svc = build_vault_and_p3d(tmp.path(), &sto, vec![p3d_9c3n, p3d_6lu7], None);

    // 2. Vault accession (`P01116`), `.p3d` chain accession (`6LU7_A`), raw AA, FASTA all resolve!
    for (parent_str, expected_ref) in [
        ("P01116", "P01116"),
        ("6LU7_A", "6LU7_A"),
        (wt_a.as_str(), "explicit_parent"),
        (&format!(">WT_KRAS\n{wt_a}"), "WT_KRAS"),
    ] {
        let mut q = ConstructAuditQuery::new(&mut_a);
        q.parent = Some(parent_str);
        q.include_epistasis = true;
        let rep = svc.audit_construct(&q).expect("parent audit");
        let fit = rep.chains[0]
            .construct_fitness
            .as_ref()
            .expect("scored fitness with parent");
        assert_eq!(
            fit.mutated_positions, 2,
            "parent={parent_str} must score strictly 2 query-vs-parent mutations (not 8 crystal mutations)"
        );
        assert_eq!(fit.reference_accession.as_deref(), Some(expected_ref));
    }

    // 3. Heterotagged homomer (`His6-TEV-A : StrepII-A`) with single-chain `parent` broadcasts cleanly.
    let his_a = format!("MGSSHHHHHHSSGENLYFQG{mut_a}");
    let strep_a = format!("MWSHPQFEK{mut_a}");
    let hetero_tag_homomer = format!(">c1\n{his_a}\n>c2\n{strep_a}");
    let mut q_hom = ConstructAuditQuery::new(&hetero_tag_homomer);
    q_hom.parent = Some("P01116");
    q_hom.include_epistasis = true;
    let rep_hom = svc
        .audit_construct(&q_hom)
        .expect("heterotagged homomer with single parent must succeed");
    assert_eq!(rep_hom.chains.len(), 2);

    // 4. Multi-chain heteromer FASTA with matching 2-chain FASTA parent succeeds.
    let heteromer_q = format!(">A\n{mut_a}\n>B\n{wt_b}");
    let heteromer_p = format!(">P_A\n{wt_a}\n>P_B\n{wt_b}");
    let mut q_het = ConstructAuditQuery::new(&heteromer_q);
    q_het.parent = Some(&heteromer_p);
    q_het.include_epistasis = true;
    let rep_het = svc
        .audit_construct(&q_het)
        .expect("2-chain heteromer with 2-chain parent");
    assert_eq!(
        rep_het.chains[0]
            .construct_fitness
            .as_ref()
            .expect("f0")
            .mutated_positions,
        2
    );
    assert_eq!(
        rep_het.chains[1]
            .construct_fitness
            .as_ref()
            .expect("f1")
            .mutated_positions,
        0
    );

    // 5. Fail-closed rejections and unrelated-parent abstention.
    assert_parent_fail_closed_cases(&svc, &mut_a, &heteromer_q, &heteromer_p);
}

fn assert_parent_fail_closed_cases(
    svc: &VaultService<LocalMmapStorage>,
    mut_a: &str,
    heteromer_q: &str,
    heteromer_p: &str,
) {
    let huge_parent = format!(">huge\n{}", "A".repeat(16_385));
    let homodimer_q = format!(">A1\n{mut_a}\n>A2\n{mut_a}");
    for (q_str, p_str) in [
        (mut_a, "NO_SUCH_ACC_999"),
        (mut_a, ">tiny\nACDEF"),
        (mut_a, huge_parent.as_str()),
        (heteromer_q, "P01116"),
        (mut_a, heteromer_p),
        (homodimer_q.as_str(), heteromer_p),
    ] {
        let mut q = ConstructAuditQuery::new(q_str);
        q.parent = Some(p_str);
        assert!(
            svc.audit_construct(&q).is_err(),
            "expected err for parent={p_str}"
        );
    }

    let mut q_unrel = ConstructAuditQuery::new(mut_a);
    q_unrel.parent = Some("P02222");
    q_unrel.include_epistasis = true;
    let rep_unrel = svc.audit_construct(&q_unrel).expect("unrelated parent");
    assert!(
        rep_unrel.chains[0].construct_fitness.is_none(),
        "Unrelated non-homologous parent must abstain from fitness scoring"
    );
}

#[test]
fn pr3_req3_cropped_full_symmetry_exact_member_and_raw_parent_batch_dms() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // 140-aa centroid; full-length WT parent diverges from centroid at pos 5..12 (outside [30..115])
    // AND shares a 1-aa lineage deletion vs centroid at pos 70 in the exact-member subtest.
    let centroid = make_diverse_seq(140, 303);
    let mut full_parent_bytes = centroid.as_bytes().to_vec();
    for slot in &mut full_parent_bytes[5..12] {
        *slot = if *slot == b'W' { b'G' } else { b'W' };
    }
    let full_parent = String::from_utf8(full_parent_bytes).expect("utf8");
    let sto = build_deep_stockholm_with_members(
        "SYM_FAM",
        "PF99303.1",
        &centroid,
        &[("P_FULL", &full_parent)],
        24,
    );
    // Cropped .p3d crystal parent covering [30..115] (85 aa).
    let cropped_parent = &full_parent[30..115];
    let p3d_crop = make_p3d_chain_input(
        "7CRP_A",
        None,
        &parse_res(cropped_parent),
        Vec::new(),
        Vec::new(),
    );
    let svc = build_vault_and_p3d(tmp.path(), &sto, vec![p3d_crop], None);

    // 1. Cropped mutant [30..115] vs. full-length parent diverging outside [30..115]:
    //    scores strictly its 1 inside-domain mutation (`mutated_positions == 1`, zero outside leakage).
    let mut cropped_mut_bytes = cropped_parent.as_bytes().to_vec();
    cropped_mut_bytes[20] = if cropped_mut_bytes[20] == b'P' {
        b'W'
    } else {
        b'P'
    };
    let cropped_mut = String::from_utf8(cropped_mut_bytes).expect("utf8");
    let mut q_crop = ConstructAuditQuery::new(&cropped_mut);
    q_crop.parent = Some("P_FULL");
    q_crop.include_epistasis = true;
    let rep_crop = svc
        .audit_construct(&q_crop)
        .expect("cropped vs full parent");
    let fit_crop = rep_crop.chains[0]
        .construct_fitness
        .as_ref()
        .expect("cropped fitness");
    assert_eq!(fit_crop.mutated_positions, 1);

    // 2. Full-length WT audited against cropped `.p3d` parent `7CRP_A`:
    //    symmetric `DomainScoped`, ΔE = 0.00, 0 false conservation errors!
    let mut q_full_wt = ConstructAuditQuery::new(&full_parent);
    q_full_wt.parent = Some("7CRP_A");
    q_full_wt.include_epistasis = true;
    let rep_full_wt = svc
        .audit_construct(&q_full_wt)
        .expect("full WT vs cropped .p3d parent");
    let fit_full_wt = rep_full_wt.chains[0]
        .construct_fitness
        .as_ref()
        .expect("full WT DomainScoped fitness");
    assert_eq!(fit_full_wt.mutated_positions, 0);
    assert_eq!(fit_full_wt.delta_e_total, 0.0);
    assert!(
        matches!(
            fit_full_wt.fitness_scope,
            Some(FitnessScope::DomainScoped { .. })
        ),
        "Full-length WT vs cropped .p3d parent must emit DomainScoped: {:?}",
        fit_full_wt.fitness_scope
    );
    assert!(
        !rep_full_wt
            .issues
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::UltraconservedViolation)
    );

    // 3-5. Exact vault member vs. self/distinct parent + raw parent batch & DMS.
    assert_exact_member_and_raw_parent_batch_dms(&svc, &full_parent, &cropped_mut);
}

fn assert_exact_member_and_raw_parent_batch_dms(
    svc: &VaultService<LocalMmapStorage>,
    full_parent: &str,
    cropped_mut: &str,
) {
    let mut distinct_parent_bytes = full_parent.as_bytes().to_vec();
    for pos in [50usize, 65usize] {
        distinct_parent_bytes[pos] = if distinct_parent_bytes[pos] == b'K' {
            b'E'
        } else {
            b'K'
        };
    }
    let distinct_parent = String::from_utf8(distinct_parent_bytes).expect("utf8");
    let mut q_self = ConstructAuditQuery::new(full_parent);
    q_self.parent = Some("P_FULL");
    q_self.include_epistasis = true;
    let rep_self = svc.audit_construct(&q_self).expect("self parent");
    assert_eq!(
        rep_self.chains[0]
            .construct_fitness
            .as_ref()
            .expect("f")
            .mutated_positions,
        0
    );

    let mut q_dist = ConstructAuditQuery::new(full_parent);
    q_dist.parent = Some(&distinct_parent);
    q_dist.include_epistasis = true;
    let rep_dist = svc
        .audit_construct(&q_dist)
        .expect("distinct parent on exact member");
    assert_eq!(
        rep_dist.chains[0]
            .construct_fitness
            .as_ref()
            .expect("f")
            .mutated_positions,
        2
    );

    let batch = vec![
        format!(">wt\n{distinct_parent}"),
        format!(">mut1\n{full_parent}"),
    ];
    let mut q_raw_batch = ConstructAuditQuery::new("");
    q_raw_batch.parent = Some(&distinct_parent);
    q_raw_batch.batch_construct_seqs = Some(&batch);
    q_raw_batch.dms_span = Some(cspan(40, 50));
    q_raw_batch.include_epistasis = true;
    let rep_raw_batch = svc
        .audit_construct(&q_raw_batch)
        .expect("empty seq + raw parent + batch + dms");
    assert!(rep_raw_batch.batch_leaderboard.is_some());
    assert_eq!(
        rep_raw_batch
            .dms_window
            .as_ref()
            .expect("dms_window")
            .window_cols,
        11
    );

    let mut q_combo = ConstructAuditQuery::new(cropped_mut);
    q_combo.parent = Some(&distinct_parent);
    q_combo.batch_construct_seqs = Some(&batch);
    q_combo.include_epistasis = true;
    assert!(
        svc.audit_construct(&q_combo)
            .expect("fasta_or_seq + distinct parent + batch")
            .batch_leaderboard
            .is_some()
    );
}

// ============================================================================
// Requirement 4 (RW-13): Deletion vs. Mixed vs. Substitution Conservation Prose
// & 2RH1_A GPCR-T4L 16-aa Interior Micro-Island Stripping
// ============================================================================

#[test]
fn pr3_req4_deletion_mixed_substitution_prose_and_2rh1_interior_micro_island_strip() {
    let seq = parse_res(&make_diverse_seq(60, 44));
    let chain = make_minimal_chain_dto(&seq);

    let mk_viol = |pos: u16, defect: ConstructDefectKind| ConstructColumnViolationDto {
        centroid_col_1based: CentroidCol1::new(pos).expect("col"),
        query_pos_1based: Some(cpos(pos)),
        conserved_residue: "W".to_owned(),
        actual_residue: (defect == ConstructDefectKind::Substituted).then(|| "A".to_owned()),
        defect_kind: defect,
        shannon_entropy_bits: 0.10,
        clade_occupancy: 0.98,
        in_cofactor_contact: false,
        severity_tier: ViolationSeverityTier::ConservativeWarning,
        domain_attribution: None,
    };

    // 1. Deletion-only -> "conserved clade column deletion(s)" (NEVER "substitution(s)").
    let clade_del = CladeEvalOutcome::Evaluated {
        cluster_homologs: 30,
        aligned_homologs: 30,
        aligned_neff: 18.0,
        aligned_pct_id: 96.0,
        aligned_span: None,
        unaudited_segments: Vec::new(),
        violations: vec![mk_viol(15, ConstructDefectKind::Deleted)],
    };
    let diags_del = run_diags(&chain, &clade_del, &FitnessEvalOutcome::NotApplicable);
    let del_msg = &diags_del
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::ConservedColumnViolation)
        .expect("CONSERVED_COLUMN_VIOLATION del")
        .message;
    assert!(
        del_msg.contains("conserved clade column deletion(s)")
            && !del_msg.contains("substitution(s)"),
        "Deletion-only prose mismatch: {del_msg}"
    );

    // 2. Mixed -> "conserved clade column violation(s) (1 substitution(s), 1 deletion(s))".
    let clade_mix = CladeEvalOutcome::Evaluated {
        cluster_homologs: 30,
        aligned_homologs: 30,
        aligned_neff: 18.0,
        aligned_pct_id: 96.0,
        aligned_span: None,
        unaudited_segments: Vec::new(),
        violations: vec![
            mk_viol(15, ConstructDefectKind::Substituted),
            mk_viol(25, ConstructDefectKind::Deleted),
        ],
    };
    let diags_mix = run_diags(&chain, &clade_mix, &FitnessEvalOutcome::NotApplicable);
    let mix_msg = &diags_mix
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::ConservedColumnViolation)
        .expect("CONSERVED_COLUMN_VIOLATION mix")
        .message;
    assert!(
        mix_msg.contains("conserved clade column violation(s) (1 substitution(s), 1 deletion(s))"),
        "Mixed prose mismatch: {mix_msg}"
    );

    // 3. Substitution-only -> "conserved clade column substitution(s)".
    let clade_sub = CladeEvalOutcome::Evaluated {
        cluster_homologs: 30,
        aligned_homologs: 30,
        aligned_neff: 18.0,
        aligned_pct_id: 96.0,
        aligned_span: None,
        unaudited_segments: Vec::new(),
        violations: vec![mk_viol(15, ConstructDefectKind::Substituted)],
    };
    let diags_sub = run_diags(&chain, &clade_sub, &FitnessEvalOutcome::NotApplicable);
    let sub_msg = &diags_sub
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::ConservedColumnViolation)
        .expect("CONSERVED_COLUMN_VIOLATION sub")
        .message;
    assert!(
        sub_msg.contains("conserved clade column substitution(s)"),
        "Substitution-only prose mismatch: {sub_msg}"
    );
}

#[test]
fn pr3_req4_2rh1_interior_micro_island_strip_and_conserved_helix_control() {
    // Deterministic ADRB2-T4L (2RH1_A) topology test:
    // 22..=203 (high-ID core, 182 aa), 92-aa gap, spurious 16-aa island 296..=311 (5/16 = 31% ID),
    // 49-aa gap, 361..=426 (high-ID core, 66 aa).
    let mk_block = |s1: u16, e1: u16, exact: usize| AlignedQueryBlock {
        s0: usize::from(s1) - 1,
        e0: usize::from(e1),
        exact_matches: exact,
    };
    let mut stripped = vec![
        mk_block(22, 203, 175),
        mk_block(296, 311, 5), // 16 aa, 31.25% exact ID, flanked by 92-aa & 49-aa gaps
        mk_block(361, 426, 63),
    ];
    strip_micro_islands_fixed_point(&mut stripped);
    assert_eq!(stripped.len(), 2);
    assert_eq!(stripped[0].e0, 203);
    assert_eq!(stripped[1].s0, 360);
    assert_eq!(stripped[1].s0 - stripped[0].e0, 157);

    let mut preserved = vec![
        mk_block(22, 203, 175),
        mk_block(296, 311, 8), // 50% exact ID -> conserved secondary-structure element
        mk_block(361, 426, 63),
    ];
    strip_micro_islands_fixed_point(&mut preserved);
    assert_eq!(preserved.len(), 3);
}

// ============================================================================
// Requirement 5: Stage-5 Coherence Firewall Rule 31
// (`CoherenceViolationKind::Mpnn3dOnlyClusterCentroidProse = 31`)
// ============================================================================

#[test]
fn pr3_req5_coherence_rule31_catches_mpnn_centroid_hopf_leaks_with_zero_fpr() {
    let seq = parse_res(&make_diverse_seq(60, 31));
    let mut chain = make_minimal_chain_dto(&seq);
    chain.primary_template = Some("6L27_A".to_owned());
    chain.construct_fitness = Some(ConstructFitnessSummary {
        mutated_positions: 2,
        delta_e_indep: -4.8,
        delta_e_total: -4.8,
        effect_class: Some(MutationalEffectClass::Destabilizing),
        reference_accession: Some("6L27_A".to_owned()),
        reference_pct_id: 96.7,
        mpnn_3d_delta_e: Some(-4.8),
        fitness_source: Some(FitnessSource::Mpnn3dOnly),
        ..ConstructFitnessSummary::default()
    });

    let base_report = crate::ConstructAuditReportDto {
        status: ConstructPreFlightStatus::Warning,
        intent: ConstructCompartmentIntent::Cytosolic,
        host: pvault_core::biophysics::ExpressionHost::Auto,
        chains: vec![chain],
        ..Default::default()
    };

    // 1. Clean Mpnn3dOnly warning citing 3D template + ProteinMPNN -> 0 Rule 31 violations.
    let mut clean_rep = base_report.clone();
    clean_rep.issues.push(AuditIssueDto {
        severity: AuditIssueSeverity::Warning,
        category: pvault_core::biophysics::ConstructDiagnosticCategory::EvolutionaryEpistasis,
        code: AuditDiagnosticCode::EvolutionaryFitnessDestabilizing,
        chain_id: Some(1),
        chain_ids: Vec::new(),
        span: None,
        message: "3D structural fitness vs. 3D template '6L27_A' (Dauparas et al., 2022; ProteinMPNN): ΔE = -4.80.".to_owned(),
        remediation: None,
        action_kind: None,
        action_payload: None,
        posterior_probability: None,
        evidence_terms: Vec::new(),
    });
    assert!(
        !check_report_coherence(&clean_rep)
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::Mpnn3dOnlyClusterCentroidProse),
        "Clean Mpnn3dOnly prose must produce 0 Rule 31 violations"
    );

    // 2. Leaky Mpnn3dOnly warning citing "cluster centroid" or "Hopf et al., 2017" -> caught!
    for bad_msg in [
        "Destabilizing vs. cluster centroid '6L27_A' (ΔE = -4.80).",
        "Destabilizing vs. 3D template '6L27_A' (Hopf et al., 2017).",
    ] {
        let mut bad_rep = base_report.clone();
        bad_rep.issues.push(AuditIssueDto {
            severity: AuditIssueSeverity::Warning,
            category: pvault_core::biophysics::ConstructDiagnosticCategory::EvolutionaryEpistasis,
            code: AuditDiagnosticCode::EvolutionaryFitnessDestabilizing,
            chain_id: Some(1),
            chain_ids: Vec::new(),
            span: None,
            message: bad_msg.to_owned(),
            remediation: None,
            action_kind: None,
            action_payload: None,
            posterior_probability: None,
            evidence_terms: Vec::new(),
        });
        assert!(
            check_report_coherence(&bad_rep)
                .iter()
                .any(|v| v.kind == CoherenceViolationKind::Mpnn3dOnlyClusterCentroidProse),
            "Leaky Mpnn3dOnly warning must be caught by Rule 31: {bad_msg}"
        );
    }

    // 3. Leaky Mpnn3dOnly-origin EPISTASIS_FITNESS_SKIPPED across orphan/evaluated/post_crop
    //    vs. legitimate MSA-origin skip.
    assert_rule31_skipped_and_post_crop(&base_report);
}

fn assert_rule31_skipped_and_post_crop(base_report: &crate::ConstructAuditReportDto) {
    let mut skip_orphan = base_report.clone();
    skip_orphan.chains[0].construct_fitness = None;
    skip_orphan.chains[0].cluster_id = None;
    skip_orphan.checks.skipped.push(SkippedCheckDto {
        code: AuditDiagnosticCode::EpistasisFitnessSkipped,
        chain_id: Some(1),
        reason:
            "Unanchored 3D fitness abstained vs. cluster centroid '6L27_A' (Hopf et al., 2017)."
                .to_owned(),
    });
    assert!(
        check_report_coherence(&skip_orphan)
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::Mpnn3dOnlyClusterCentroidProse)
    );

    let mut skip_template_match = base_report.clone();
    skip_template_match.chains[0].construct_fitness = None;
    skip_template_match.chains[0].cluster_id = Some(5);
    skip_template_match.chains[0].neff = Some(20.0);
    skip_template_match.checks.skipped.push(SkippedCheckDto {
        code: AuditDiagnosticCode::EpistasisFitnessSkipped,
        chain_id: Some(1),
        reason: "Unanchored abstention vs. cluster centroid '6L27_A'.".to_owned(),
    });
    assert!(
        check_report_coherence(&skip_template_match)
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::Mpnn3dOnlyClusterCentroidProse)
    );

    let mut legit_msa_skip = base_report.clone();
    legit_msa_skip.chains[0].construct_fitness = None;
    legit_msa_skip.chains[0].cluster_id = Some(5);
    legit_msa_skip.chains[0].neff = Some(20.0);
    legit_msa_skip.checks.skipped.push(SkippedCheckDto {
        code: AuditDiagnosticCode::EpistasisFitnessSkipped,
        chain_id: Some(1),
        reason: "Evolutionary mutational fitness abstained against cluster centroid 'P04637' (Hopf et al., 2017)."
            .to_owned(),
    });
    assert!(
        !check_report_coherence(&legit_msa_skip)
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::Mpnn3dOnlyClusterCentroidProse)
    );

    let mut post_crop_leak = base_report.clone();
    post_crop_leak.chains[0].construct_fitness = None;
    post_crop_leak.chains[0].cluster_id = None;
    post_crop_leak.post_crop = Some(PostCropDeltaDto {
        evaluated_chain_ids: vec![1],
        issues: Vec::new(),
        resolved_codes: Vec::new(),
        checks: crate::AuditChecksSummaryDto {
            passed: Vec::new(),
            chain_passed: Vec::new(),
            skipped: vec![SkippedCheckDto {
                code: AuditDiagnosticCode::EpistasisFitnessSkipped,
                chain_id: Some(1),
                reason: "Unanchored 3D fitness abstained vs. cluster centroid '6L27_A'.".to_owned(),
            }],
        },
    });
    assert!(
        check_report_coherence(&post_crop_leak)
            .iter()
            .any(|v| v.kind == CoherenceViolationKind::Mpnn3dOnlyClusterCentroidProse)
    );
}

#[test]
fn pr3_req3_multidomain_explicit_parent_and_chimera_unrelated_domain_isolation() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // Domain A (75 aa): parent differs from centroid at 10 positions (~86.7% centroid ID < 90%),
    // while query mutates only 1 position vs. parent (98.7% parent ID).
    // Domain B (75 aa): unrelated WT domain fused to Domain A in a 2-domain chimera.
    let dom_a_cent = make_diverse_seq(75, 401);
    let mut dom_a_parent_bytes = dom_a_cent.as_bytes().to_vec();
    for p in [3, 9, 15, 21, 27, 33, 39, 45, 51, 57] {
        dom_a_parent_bytes[p] = if dom_a_parent_bytes[p] == b'V' {
            b'I'
        } else {
            b'V'
        };
    }
    let dom_a_parent = String::from_utf8(dom_a_parent_bytes).expect("utf8");
    let mut dom_a_mut_bytes = dom_a_parent.as_bytes().to_vec();
    dom_a_mut_bytes[30] = if dom_a_mut_bytes[30] == b'P' {
        b'W'
    } else {
        b'P'
    };
    let dom_a_mut = String::from_utf8(dom_a_mut_bytes).expect("utf8");

    let dom_b_wt = make_diverse_seq(75, 402);
    let linker = "GGGGSGGGGSGGGGS";
    let chimera = format!("{dom_a_mut}{linker}{dom_b_wt}");

    let sto = format!(
        "{}{}",
        build_deep_stockholm_with_members(
            "DOM_A",
            "PF99401.1",
            &dom_a_cent,
            &[("P_DOMA", &dom_a_parent)],
            24
        ),
        build_deep_stockholm_with_members(
            "DOM_B",
            "PF99402.1",
            &dom_b_wt,
            &[("P_DOMB", &dom_b_wt)],
            24
        ),
    );
    let svc = build_vault_and_p3d(tmp.path(), &sto, Vec::new(), None);

    let mut q = ConstructAuditQuery::new(&chimera);
    q.parent = Some("P_DOMA");
    q.include_epistasis = true;
    let rep = svc
        .audit_construct(&q)
        .expect("multidomain chimera with single-domain parent");
    let fit = rep.chains[0]
        .construct_fitness
        .as_ref()
        .expect("multidomain explicit parent must score Domain A");
    assert_eq!(fit.reference_accession.as_deref(), Some("P_DOMA"));
    assert_eq!(
        fit.mutated_positions, 1,
        "Only Domain A's 1 query-vs-parent mutation should be scored (not unrelated Domain B)"
    );
    assert!(
        fit.reference_pct_id >= 95.0,
        "Parent-anchored multi-domain identity must use parent identity (~98.7%), got {}",
        fit.reference_pct_id
    );
    assert!(
        !rep.issues.iter().any(|d| {
            d.code == AuditDiagnosticCode::UltraconservedViolation
                && d.span.is_some_and(|sp| sp.start_1based() > 75)
        }),
        "Unrelated WT Domain B (aa 91..=165) in chimera must remain unanchored with 0 FP errors: {:?}",
        rep.issues
    );
}

#[test]
fn pr3_cr1_explicit_parent_domain_scoped_populates_unscored_out_of_domain_positions() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let models = write_tiny_mpnn_model(tmp.path());
    // 160-aa full-length parent: MSA clade covers aa 1..=80 (50% cargo -> DomainScoped), while
    // query mutates aa 140 (strictly outside scored_span 1..=80) plus aa 20 inside scored_span.
    let dom1 = make_diverse_seq(80, 501);
    let tail2 = make_diverse_seq(80, 502);
    let full_parent = format!("{dom1}{tail2}");
    let mut query_bytes = full_parent.as_bytes().to_vec();
    query_bytes[19] = if query_bytes[19] == b'P' { b'W' } else { b'P' }; // pos 20 (inside 1..=80)
    query_bytes[139] = if query_bytes[139] == b'P' { b'W' } else { b'P' }; // pos 140 (outside)
    let query_seq = String::from_utf8(query_bytes).expect("utf8");

    // 1. MSA explicit-parent DomainScoped populates unscored_out_of_domain_positions = [140] + passes Rule 23.
    let sto =
        build_deep_stockholm_with_members("D1_FAM", "PF99501.1", &dom1, &[("P_D1", &dom1)], 24);
    let svc = build_vault_and_p3d(tmp.path(), &sto, Vec::new(), None);
    let mut q = ConstructAuditQuery::new(&query_seq);
    q.parent = Some(&full_parent);
    q.include_epistasis = true;
    let rep = svc
        .audit_construct(&q)
        .expect("domain-scoped explicit parent");
    let fit = rep.chains[0]
        .construct_fitness
        .as_ref()
        .expect("DomainScoped fitness");
    assert!(matches!(
        fit.fitness_scope,
        Some(FitnessScope::DomainScoped { .. })
    ));
    assert_eq!(fit.unscored_out_of_domain_positions, vec![cpos(140)]);
    assert!(
        check_report_coherence(&rep).is_empty(),
        "DomainScoped explicit-parent report must satisfy all coherence rules (incl. Rule 23): {:?}",
        check_report_coherence(&rep)
    );

    // 2. Mpnn3dOnly explicit-parent DomainScoped also populates unscored_out_of_domain_positions = [140].
    let p3d_d1 = build_synthetic_p3d(&parse_res(&dom1), "8DOM1_A");
    let parent_obj = ResolvedParentChain {
        label: "FULL_P".to_owned(),
        source: ResolvedParentSource::RawSequence {
            label: "FULL_P".to_owned(),
        },
        residues: parse_res(&full_parent),
    };
    let mut cache = ChainMpnnCache::default();
    let mpnn_out = try_evaluate_mpnn_3d_only_fitness_outcome(
        &Mpnn3dOnlyEvalInput {
            mature_residues: &parse_res(&query_seq),
            mature_start_offset0: 0,
            p3d: &p3d_d1,
            mpnn_models: &models,
            explicit_cluster_selector: false,
            explicit_parent: Some(&parent_obj),
        },
        &mut cache,
    )
    .expect("Mpnn3dOnly DomainScoped");
    let mpnn_sum = mpnn_out.scored().expect("Mpnn3dOnly scored");
    assert!(matches!(
        mpnn_sum.fitness_scope,
        Some(FitnessScope::DomainScoped { .. })
    ));
    assert_eq!(mpnn_sum.unscored_out_of_domain_positions, vec![cpos(140)]);
}

#[test]
fn pr3_cr1_multidomain_chimera_zero_mut_parent_domain_immune_to_unanchored_partner() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // Domain A (75 aa): query matches parent `P_DOMA` 100% (0 mutations, ΔE = 0.00).
    // Domain B (75 aa): unrelated unanchored partner carrying an extreme conserved-column
    // difference (`col_impossible` -> `ConservativeWarning` / `any_unanchored_impossible_site = true`).
    let dom_a = make_diverse_seq(75, 601);
    let dom_b_cent = make_diverse_seq(75, 602);
    let mut dom_b_orth_bytes = dom_b_cent.as_bytes().to_vec();
    dom_b_orth_bytes[35] = if dom_b_orth_bytes[35] == b'P' {
        b'W'
    } else {
        b'P'
    };
    let dom_b_orth = String::from_utf8(dom_b_orth_bytes).expect("utf8");
    let chimera = format!("{dom_a}GGGGSGGGGSGGGGS{dom_b_orth}");

    let sto = format!(
        "{}{}",
        build_deep_stockholm_with_members("CHIM_A", "PF99601.1", &dom_a, &[("P_DOMA", &dom_a)], 24),
        build_deep_stockholm_with_members("CHIM_B", "PF99602.1", &dom_b_cent, &[], 24),
    );
    let svc = build_vault_and_p3d(tmp.path(), &sto, Vec::new(), None);
    let mut q = ConstructAuditQuery::new(&chimera);
    q.parent = Some("P_DOMA");
    q.include_epistasis = true;
    let rep = svc.audit_construct(&q).expect("chimera zero-mut parent");
    let fit = rep.chains[0]
        .construct_fitness
        .as_ref()
        .expect("parent-matched domain A fitness");
    assert_eq!(fit.mutated_positions, 0);
    assert_eq!(fit.delta_e_total, 0.0);
    assert_eq!(fit.effect_class, Some(MutationalEffectClass::NearlyNeutral));
    assert!(
        !rep.issues
            .iter()
            .any(|d| d.code == AuditDiagnosticCode::EvolutionaryFitnessDestabilizing),
        "Unanchored chimeric partner defect must NOT flip 0-mutation parent match to Destabilizing: {:?}",
        rep.issues
    );
}
