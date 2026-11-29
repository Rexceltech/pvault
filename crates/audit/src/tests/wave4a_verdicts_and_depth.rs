//! Wave 4 Lane A regression tests:
//! 1. Parent-anchored & ultraconserved/buried-core ΔE verdict escalation + `INV-W4A-1`..`INV-W4A-4`.
//! 2. 3D DOMAK broken-core-contact domain bisection detection (`INV-W4A-5`, `INV-W4A-6`).
//! 3. Uniform `DeepCladeEvidence` gate on `SERp`, `MI_APC`, and twilight-zone clades (`INV-W4A-7`).
//! 4. Construct-frame `1-based` `epistasis.top_couplings` & fusion rebasing (`INV-W4A-8`).
//! 5. Pass-2 chimera domain cover, tight mapped bounds, `.p3d.p1d` fallback, and `domains[]` /
//!    full `(G4S)n` `inter_domain_linkers` recovery (`INV-W4A-9`).

use super::super::chain_eval::{
    ChainAuditExecutionMode, CladeAlignmentStats, CladeEvalOutcome, DeepCladeEvidence,
    DomainCompleteness, FitnessEvalOutcome, LinkerEvalOutcome, RescueTrackOutcome,
    ShallowCladeReason, SurfaceCysEval,
};
use super::super::diagnostics::{AuditedSlice, OrthologComplexContext, emit_slice_diagnostics};
use super::super::domak_3d::evaluate_construct_domain_completeness_domak_3d;
use super::super::projection::AtomConstructProjection;
use super::super::surface_and_rescue::{
    AfdbDisorderTrack, PrecomputedChainSpineCore, ProssRescueAbstention, RescueEval3dContext,
    SerpRescueAbstention,
};
use super::super::*;
use super::fixtures::{
    build_partial_domain_rescue_fixture, build_synthetic_precomputed_3d, cspan,
    derive_test_biology_class, make_minimal_chain_dto, place_atom_with_cb,
    synthesize_compact_globular_backbone,
};
use pvault_3d::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ConstructDiagnosticSeverity, MembraneNTermTopology,
};
use pvault_core::epistasis::{
    ColumnEpistasisCoupling, ColumnEpistasisReport, ConstructFitnessSummary, EpistasisColIndex,
    EpistasisCoordinateFrame, MutationalEffectClass, compute_pairwise_indel_consistent_identity,
};
use pvault_core::types::{
    CanonicalSpan0, CentroidCol0, ClusterId, ExperimentalResolution, PolypeptideSlice, Residue,
    StructureSource, TaxId, TopologyMode,
};
use pvault_query::reader::VaultReader;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{
    LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
};
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::fmt::Write as _;
use std::io::Cursor;
use std::sync::Arc;

type AuditMmapSvc<'a> = crate::AuditSvc<'a, LocalMmapStorage>;

const CANONICAL_ALPH: &[u8; 20] = b"ACDEFGHIKLMNPQRSTVWY";

fn parse_res(s: &str) -> Vec<Residue> {
    s.bytes().filter_map(Residue::from_ascii).collect()
}

fn build_synth_p3d_chain(
    acc: &str,
    sec: Option<&str>,
    residues: &[Residue],
    atoms: &[BackboneResidueAtoms],
    source: StructureSource,
    quality_q: Vec<u8>,
) -> P3dChainInput {
    let mut frame =
        AnchoredTorsionFrame::from_cartesian(residues, atoms, None).expect("valid frame");
    let (col0_q, col1_q) = if quality_q.is_empty() {
        (0u8, 0u8)
    } else {
        let sum: u32 = quality_q.iter().map(|&q| u32::from(q)).sum();
        let mean = u8::try_from(sum / u32::try_from(quality_q.len()).expect("len")).unwrap_or(0);
        let ext = if source.is_experimental() {
            quality_q.iter().copied().max().unwrap_or(0)
        } else {
            quality_q.iter().copied().min().unwrap_or(0)
        };
        (mean, ext)
    };
    frame.quality_q = quality_q;
    P3dChainInput {
        accession: acc.to_owned(),
        secondary_accession: sec.map(str::to_owned),
        description: format!("Synthetic {acc}"),
        tax_id: TaxId::new(9606),
        residues: residues.to_vec(),
        span: CanonicalSpan0::from_raw(0, u16::try_from(residues.len()).expect("len"))
            .expect("span"),
        resolution: source
            .is_experimental()
            .then(|| ExperimentalResolution::from_angstroms(1.8))
            .flatten(),
        source,
        col0_quality_q: col0_q,
        col1_worst_quality_q: col1_q,
        states_3di: extract_3di_sequence(atoms),
        state0_frame: frame,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    }
}

fn build_service_with_optional_p3d(
    dir: &std::path::Path,
    sto: &str,
    p3d_chains: Vec<P3dChainInput>,
) -> VaultService<LocalMmapStorage> {
    let pv_path = dir.join("wave4a.pvault");
    let mut vw = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| vw.add_cluster(c)).expect("sto");
    vw.finish(&pv_path).expect("finish pv");
    let reader =
        Arc::new(VaultReader::open(LocalMmapStorage::open(&pv_path).expect("mmap")).expect("open"));
    if p3d_chains.is_empty() {
        return VaultService::new(reader);
    }
    let p3d_path = dir.join("wave4a.p3d");
    let mut sw = StructureVaultWriter::new();
    for ch in p3d_chains {
        sw.add_chain(ch).expect("add p3d chain");
    }
    sw.finish(&p3d_path).expect("finish p3d");
    let p3d_reader = Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("open p3d"))
            .expect("p3d reader"),
    );
    VaultService::new(reader).with_structure_vault(p3d_reader)
}

/// Generates a compact globular 3D backbone of `n` residues arranged in packed parallel layers
/// (spacing ~5.2 Å inside core -> abundant Cα <= 8.0 Å intra-domain contacts).
fn build_dense_globular_lobe(n: usize, origin: [f32; 3]) -> Vec<BackboneResidueAtoms> {
    let mut atoms = Vec::with_capacity(n);
    let side = 4usize;
    for i in 0..n {
        let layer = i / (side * side);
        let rem = i % (side * side);
        let row = rem / side;
        let col = rem % side;
        let x_idx = if row.is_multiple_of(2) {
            col
        } else {
            side - 1 - col
        };
        let x = origin[0] + (x_idx as f32) * 3.8;
        let y = origin[1] + (row as f32) * 4.4;
        let z = origin[2] + (layer as f32) * 4.6;
        atoms.push(place_atom_with_cb([x, y, z]));
    }
    atoms
}

fn make_diverse_protein(len: usize, seed: usize) -> Vec<u8> {
    let mut state = (seed as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(1);
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let idx = usize::try_from((state >> 32) % 20).unwrap_or(0);
            CANONICAL_ALPH[idx]
        })
        .collect()
}

fn run_diags_with_completeness(
    chain: &ChainViabilityDto,
    vault_name: Option<&str>,
    clade_outcome: &CladeEvalOutcome,
    domain_completeness: DomainCompleteness,
    pross_outcome: &RescueTrackOutcome<pvault_3d::ProssRescueMutationDto, ProssRescueAbstention>,
    serp_outcome: &RescueTrackOutcome<pvault_3d::SerpPatchDto, SerpRescueAbstention>,
) -> Vec<ConstructDiagnosticItemDto> {
    let fitness_outcome = clade_outcome.reconcile_msa_fitness(FitnessEvalOutcome::NotApplicable);
    run_diags_with_completeness_and_fitness(
        chain,
        vault_name,
        clade_outcome,
        &fitness_outcome,
        domain_completeness,
        pross_outcome,
        serp_outcome,
    )
}

fn run_diags_with_completeness_and_fitness(
    chain: &ChainViabilityDto,
    vault_name: Option<&str>,
    clade_outcome: &CladeEvalOutcome,
    fitness_outcome: &FitnessEvalOutcome,
    domain_completeness: DomainCompleteness,
    pross_outcome: &RescueTrackOutcome<pvault_3d::ProssRescueMutationDto, ProssRescueAbstention>,
    serp_outcome: &RescueTrackOutcome<pvault_3d::SerpPatchDto, SerpRescueAbstention>,
) -> Vec<ConstructDiagnosticItemDto> {
    let surface_cys_eval = SurfaceCysEval::from_surface_audit(
        chain.surface_audit.as_ref(),
        ConstructCompartmentIntent::Cytosolic,
        &chain.cofactors,
    );
    let linker_eval = LinkerEvalOutcome::from_domains_and_linkers(
        &chain.domains,
        chain.inter_domain_linkers.clone(),
    );
    emit_slice_diagnostics(&AuditedSlice {
        chain,
        vault_name,
        execution_mode: ChainAuditExecutionMode::FullProtein,
        policy: crate::AuditPolicyContext::new(
            ConstructCompartmentIntent::Cytosolic,
            pvault_core::biophysics::ExpressionHost::Auto,
            false,
            false,
        ),
        stoichiometry: crate::chain_eval::ComplexStoichiometryKind::Monomer,
        ortholog_ctx: OrthologComplexContext::MonomerOrHomomer,
        biology: derive_test_biology_class(chain),
        liability_motifs: &[],
        nglyc_sites: &[],
        selenocysteine_positions: &[],
        raw_membrane_n_term_topology: MembraneNTermTopology::Indeterminate,
        quaternary_interface_mask: pvault_core::types::FrameMaskRef::empty(),
        post_sp_cys_count: chain.cys_count,
        clade_outcome,
        fitness_outcome,
        pross_outcome,
        serp_outcome,
        surface_cys_eval: &surface_cys_eval,
        domain_completeness,
        linker_eval: &linker_eval,
        crop_decision: &crate::CropDecision::NotNeeded,
        suite_flags: crate::diagnostics::AuditSuiteRequestFlags::default(),
        one_d_ctx: crate::diagnostics::OneDDiagnosticsContext::default(),
        slice_kind: crate::diagnostics::SliceKind::FullConstruct,
        pyrrolysine_positions: &[],
        bayesian_evidence: crate::chain_eval::ChainBayesianEvidence::default(),
        organelle_outcome: crate::chain_eval::OrganelleTargetingOutcome::NotApplicable,
    })
}

#[test]
fn wave4a_req1_band1_parent_anchor_destabilizing_verdict_and_zero_wt_fp() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // Build a 100-aa protein where centroid sits at ~80% id to WT_GFP, preceded by 68 fuzzy
    // near-length distractors (len = 102) so single-pass probing would miss WT_GFP, while
    // Band-1 exact-length probing (`INV-W4A-2`) finds WT_GFP immediately.
    let wt_bytes = make_diverse_protein(100, 1);
    let mut centroid_bytes = wt_bytes.clone();
    // 80% identity to WT_GFP while preserving 8-aa stretches for k=7 syncmer seeding.
    for (pos, aa) in centroid_bytes.iter_mut().enumerate() {
        if pos % 10 < 2 {
            *aa = if *aa == b'A' { b'V' } else { b'A' };
        }
    }
    // Keep position 42 ultraconserved W across ALL members & centroid, and position 50 conserved Y.
    centroid_bytes[42] = b'W';
    centroid_bytes[50] = b'Y';
    let mut wt_gfp = wt_bytes;
    wt_gfp[42] = b'W';
    wt_gfp[50] = b'Y';
    let wt_str = std::str::from_utf8(&wt_gfp).unwrap();
    let cent_str = std::str::from_utf8(&centroid_bytes).unwrap();

    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID GFP_TEST\n#=GF AC PF99001.1\n");
    let _ = writeln!(sto, "CENTROID_GFP/1-100      {cent_str}--");
    // 180 fuzzy near-length distractors (`len = 102`, >> 64 cap) with 28-52% pairwise divergence
    // outside cols 42 & 50 so Meff Neff >= 100 (triggers site-level impossibility)
    // while cols 42 and 50 remain 100% ultraconserved W/Y.
    for i in 0..180usize {
        let mut mem = centroid_bytes.clone();
        let rand_row = make_diverse_protein(100, 1000 + i);
        let n_mut = 28 + (i % 25);
        for k in 0..n_mut {
            let col = (i * 13 + k * 7) % 100;
            if col != 42 && col != 50 {
                mem[col] = rand_row[col];
            }
        }
        mem.extend_from_slice(b"GG");
        let s = std::str::from_utf8(&mem).unwrap();
        let _ = writeln!(sto, "FUZZY_{i:03}/1-102         {s}");
    }
    // Add WT_GFP exact member AFTER the 180 fuzzy distractors.
    let _ = writeln!(sto, "WT_GFP_REF/1-100        {wt_str}--");
    sto.push_str("//\n");

    let svc = build_service_with_optional_p3d(tmp.path(), &sto, Vec::new());

    // 1. Exact WT_GFP audit: Band-1 finds WT_GFP_REF (0 mutations, 100% id, NearlyNeutral, 0 warnings).
    let wt_fasta = format!(">WT_GFP\n{wt_str}");
    let mut q_wt = ConstructAuditQuery::new(&wt_fasta);
    q_wt.include_epistasis = true;
    let rep_wt = svc.audit_construct(&q_wt).expect("wt audit");
    let ch_wt = &rep_wt.chains[0];
    let fit_wt = ch_wt.construct_fitness.as_ref().expect("wt fitness scored");
    assert_eq!(fit_wt.mutated_positions, 0);
    assert!((fit_wt.reference_pct_id - 100.0).abs() < 0.05);
    assert!(fit_wt.delta_e_total.abs() < 1e-4);
    assert_eq!(
        fit_wt.effect_class,
        Some(MutationalEffectClass::NearlyNeutral)
    );
    assert!(
        !rep_wt
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "EVOLUTIONARY_FITNESS_DESTABILIZING"),
        "Exact WT member must never trigger EVOLUTIONARY_FITNESS_DESTABILIZING: {:?}",
        rep_wt.all_diagnostics()
    );

    // 2. Core-destroyed GFP mutant (W43D + Y51D at ultraconserved sites): Band-1 anchors to
    // WT_GFP_REF (>= 90% id even though centroid is 80% id!), escalates FitnessVerdict to
    // EVOLUTIONARY_FITNESS_DESTABILIZING (Warning), sets status != Pass, and omits CLADE_CONSERVATION_PASS.
    let mut destroyed = wt_gfp;
    destroyed[42] = b'D';
    destroyed[50] = b'D';
    let dest_fasta = format!(
        ">gfp_core_destroyed\n{}",
        std::str::from_utf8(&destroyed).unwrap()
    );
    let mut q_dest = ConstructAuditQuery::new(&dest_fasta);
    q_dest.include_epistasis = true;
    let rep_dest = svc.audit_construct(&q_dest).expect("destroyed audit");
    let ch_dest = &rep_dest.chains[0];
    let fit_dest = ch_dest
        .construct_fitness
        .as_ref()
        .expect("core-destroyed mutant must anchor to WT_GFP_REF and score fitness");
    assert_eq!(fit_dest.mutated_positions, 2);
    assert!(fit_dest.reference_pct_id >= 97.5);
    assert!(fit_dest.delta_e_total < -1.0);
    assert_eq!(
        fit_dest.effect_class,
        Some(MutationalEffectClass::Destabilizing)
    );
    assert!(
        rep_dest.all_diagnostics().iter().any(|d| {
            d.code.as_str() == "EVOLUTIONARY_FITNESS_DESTABILIZING"
                && d.severity == ConstructDiagnosticSeverity::Warning
        }),
        "Expected EVOLUTIONARY_FITNESS_DESTABILIZING warning: {:?}",
        rep_dest.all_diagnostics()
    );
    assert!(
        !rep_dest
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "CLADE_CONSERVATION_PASS"),
        "Destabilizing mutant must NEVER emit CLADE_CONSERVATION_PASS: {:?}",
        rep_dest.all_diagnostics()
    );
    assert_ne!(ch_dest.status, ConstructPreFlightStatus::Pass);
}

#[test]
fn wave4a_req1_radical_buried_core_3d_escalation_and_unmutated_parent_guard() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // Moderate-depth clade (Neff ~ 12..18, < 50 so site-level impossibility does NOT fire)
    // with a compact globular 3D structure containing buried DSSP core residues (`INV-W4A-3`).
    let mut cent_bytes = make_diverse_protein(120, 21);
    let cent_res = parse_res(std::str::from_utf8(&cent_bytes).unwrap());
    let atoms = synthesize_compact_globular_backbone(&cent_res);
    let dssp =
        pvault_3d::dssp::compute_dssp_secondary_structure_with_gaps(&atoms, Some(&cent_res), &[]);
    let (hotspots, _) = pvault_3d::compute_spatial_conservation_and_hse(&atoms, None);
    let buried_cols: Vec<usize> = (10..110)
        .filter(|&i| {
            dssp.is_core(i) && hotspots[i].hse_up > pvault_3d::SURFACE_LIABILITY_HSE_UP_MAX
        })
        .collect();
    assert!(
        buried_cols.len() >= 2,
        "Synthetic globular backbone must have >= 2 StructuredBuried DSSP core sites"
    );
    let core_mut_col = buried_cols[0];
    let core_wt_diff_col = buried_cols[1];
    cent_bytes[core_mut_col] = b'I';
    cent_bytes[core_wt_diff_col] = b'L';
    let mut parent_bytes = cent_bytes.clone();
    // Parent differs from centroid at `core_wt_diff_col` (V vs L) so we test the unmutated-site guard!
    parent_bytes[core_wt_diff_col] = b'V';
    let cent_str = std::str::from_utf8(&cent_bytes).unwrap();
    let parent_str = std::str::from_utf8(&parent_bytes).unwrap();

    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID CORE3D_TEST\n#=GF AC PF99009.1\n");
    let _ = writeln!(sto, "P99009/1-120       {cent_str}");
    for i in 0..18usize {
        let mut mem = cent_bytes.clone();
        let rand_row = make_diverse_protein(120, 2000 + i);
        for col in 0..120usize {
            if col != core_mut_col && col != core_wt_diff_col && (col + i) % 4 == 0 {
                mem[col] = rand_row[col];
            }
        }
        let _ = writeln!(
            sto,
            "CORE_M{i:02}/1-120     {}",
            std::str::from_utf8(&mem).unwrap()
        );
    }
    let _ = writeln!(sto, "PARENT_WT/1-120    {parent_str}");
    sto.push_str("//\n");

    let cent_res_final = parse_res(cent_str);
    let p3d_chain = build_synth_p3d_chain(
        "1COR_A",
        Some("P99009"),
        &cent_res_final,
        &atoms,
        StructureSource::AlphaFold3,
        vec![92u8; cent_res_final.len()],
    );
    let svc = build_service_with_optional_p3d(tmp.path(), &sto, vec![p3d_chain]);

    // 1. Unmutated buried site (`construct_aa == parent_aa != centroid_aa`): 1 benign variable-site
    // change away from parent -> ZERO EVOLUTIONARY_FITNESS_DESTABILIZING false positive!
    let mut benign_mut = parent_bytes.clone();
    let var_col = (0..120)
        .find(|&c| c != core_mut_col && c != core_wt_diff_col && !dssp.is_core(c))
        .unwrap_or(0);
    benign_mut[var_col] = if benign_mut[var_col] == b'S' {
        b'T'
    } else {
        b'S'
    };
    let benign_fasta = format!(">benign_wt\n{}", std::str::from_utf8(&benign_mut).unwrap());
    let rep_benign = svc
        .audit_construct(&ConstructAuditQuery::new(&benign_fasta))
        .expect("benign audit");
    assert!(
        !rep_benign
            .all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "EVOLUTIONARY_FITNESS_DESTABILIZING"),
        "Unmutated buried site (construct==parent!=centroid) must not false-positive: {:?}",
        rep_benign.all_diagnostics()
    );

    // 2. Radical buried-core mutation (I -> D at `core_mut_col`, aa_freq == 0.0, ΔΔE <= -4.0)
    // escalates to EVOLUTIONARY_FITNESS_DESTABILIZING even with Neff < 50!
    let mut radical = parent_bytes;
    radical[core_mut_col] = b'D';
    let rad_fasta = format!(">radical_core\n{}", std::str::from_utf8(&radical).unwrap());
    let rep_rad = svc
        .audit_construct(&ConstructAuditQuery::new(&rad_fasta))
        .expect("radical core audit");
    assert!(
        rep_rad.all_diagnostics().iter().any(|d| {
            d.code.as_str() == "EVOLUTIONARY_FITNESS_DESTABILIZING"
                && d.severity == ConstructDiagnosticSeverity::Warning
        }),
        "Radical buried-core substitution (I->D) must escalate at Neff >= 5: {:?}",
        rep_rad.all_diagnostics()
    );
}

#[test]
fn wave4a_req1_natural_ortholog_drift_omits_negative_delta_e_in_pass() {
    let wt_bytes = make_diverse_protein(100, 1);
    let wt_str = std::str::from_utf8(&wt_bytes).unwrap();
    let mut ch_drift = make_minimal_chain_dto(&parse_res(wt_str));
    ch_drift.homolog_count = 60;
    ch_drift.neff = Some(30.0);
    let drift_summary = ConstructFitnessSummary {
        mutated_positions: 4,
        delta_e_indep: -5.2,
        delta_e_epistatic: 0.0,
        delta_e_total: -5.2,
        effect_class: None,
        reference_accession: Some("CENTROID_GFP".to_owned()),
        reference_pct_id: 96.0,
        mpnn_3d_delta_e: None,
        fitness_source: None,
        fitness_scope: None,
        unscored_out_of_domain_positions: Vec::new(),
    };
    let drift_clade = CladeEvalOutcome::Audited {
        cluster_homologs: 60,
        aligned_homologs: 60,
        neff: 30.0,
        aligned_pct_id: 96.0,
        violations: Vec::new(),
        aligned_span: None,
        unaudited_segments: Vec::new(),
    };
    let drift_fitness = FitnessEvalOutcome::scored_from_summary(drift_summary);
    let drift_diags = run_diags_with_completeness_and_fitness(
        &ch_drift,
        Some("uniref30_2601"),
        &drift_clade,
        &drift_fitness,
        DomainCompleteness::Complete,
        &RescueTrackOutcome::NotRequested,
        &RescueTrackOutcome::NotRequested,
    );
    assert!(
        !drift_diags
            .iter()
            .any(|d| d.code.as_str() == "EVOLUTIONARY_FITNESS_DESTABILIZING"),
        "Natural ortholog drift (`DeleteriousInfo`) must not warn: {drift_diags:?}"
    );
    let pass_diag = drift_diags
        .iter()
        .find(|d| d.code.as_str() == "CLADE_CONSERVATION_PASS")
        .expect("clean natural ortholog emits CLADE_CONSERVATION_PASS");
    assert!(
        !pass_diag.message.contains("ΔE = -"),
        "CLADE_CONSERVATION_PASS must NEVER print a negative destabilizing ΔE (`INV-W4A-4`): {}",
        pass_diag.message
    );
}

#[test]
fn wave4a_req1_src_human_splice_indel_and_inv_w4a_1_conservation() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // SRC_HUMAN analog: WT member (120 aa) lacks a 23-aa internal splice insert present in
    // the cluster centroid (143 aa), preceded by 68 fuzzy distractors.
    let wt_left = make_diverse_protein(55, 2);
    let wt_right = make_diverse_protein(65, 3);
    let splice_ins = make_diverse_protein(23, 5);
    let mut centroid_bytes = Vec::with_capacity(143);
    centroid_bytes.extend_from_slice(&wt_left);
    centroid_bytes.extend_from_slice(&splice_ins);
    centroid_bytes.extend_from_slice(&wt_right);

    let mut wt_src = Vec::with_capacity(120);
    wt_src.extend_from_slice(&wt_left);
    wt_src.extend_from_slice(&wt_right);

    // Check pure `INV-W4A-1` conservation math on a construct with internal indel + 2 substitutions.
    let mut del_plus_sub = wt_src.clone();
    del_plus_sub[10] = if del_plus_sub[10] == b'K' { b'E' } else { b'K' };
    del_plus_sub[90] = if del_plus_sub[90] == b'R' { b'D' } else { b'R' };
    let pair = compute_pairwise_indel_consistent_identity(
        &parse_res(std::str::from_utf8(&del_plus_sub).unwrap()),
        &parse_res(std::str::from_utf8(&centroid_bytes).unwrap()),
    );
    assert_eq!(pair.internal_indel_positions, 23);
    assert_eq!(pair.total_mutated_positions, 25);
    let denom = pair.aligned_positions + pair.internal_indel_positions;
    assert_eq!(
        pair.exact_matches + pair.total_mutated_positions,
        denom,
        "INV-W4A-1 exact conservation violated: {pair:?}"
    );
    let expected_pct =
        (f32::from(pair.exact_matches) * 100.0 / f32::from(denom) * 10.0).round() / 10.0;
    assert!((pair.pct_id() - expected_pct).abs() < 0.06);

    // Build Stockholm cluster with centroid (143 aa), 68 fuzzy distractors (122 aa), and WT_SRC (120 aa).
    let cent_str = std::str::from_utf8(&centroid_bytes).unwrap();
    let wt_str = std::str::from_utf8(&wt_src).unwrap();
    let wt_left_str = std::str::from_utf8(&wt_left).unwrap();
    let wt_right_str = std::str::from_utf8(&wt_right).unwrap();
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID SRC_TEST\n#=GF AC PF99002.1\n");
    let _ = writeln!(sto, "SRC_CENTROID/1-143      {cent_str}");
    let gap21 = "-".repeat(21);
    let gap23 = "-".repeat(23);
    for i in 0..68usize {
        let mut left = wt_left.clone();
        let mut right = wt_right.clone();
        let l_len = left.len();
        let r_len = right.len();
        for p in 0..16usize {
            let l_pos = (i * 5 + p * 7) % l_len;
            let l_idx = (i + p * 3) % 20;
            left[l_pos] = if CANONICAL_ALPH[l_idx] == left[l_pos] {
                CANONICAL_ALPH[(l_idx + 1) % 20]
            } else {
                CANONICAL_ALPH[l_idx]
            };
            let r_pos = (i * 7 + p * 7) % r_len;
            let r_idx = (i + p * 5) % 20;
            right[r_pos] = if CANONICAL_ALPH[r_idx] == right[r_pos] {
                CANONICAL_ALPH[(r_idx + 1) % 20]
            } else {
                CANONICAL_ALPH[r_idx]
            };
        }
        let l_s = std::str::from_utf8(&left).unwrap();
        let r_s = std::str::from_utf8(&right).unwrap();
        let _ = writeln!(sto, "SRC_FUZZ_{i:03}/1-122      {l_s}AA{gap21}{r_s}");
    }
    let _ = writeln!(
        sto,
        "P12931_SRC/1-120        {wt_left_str}{gap23}{wt_right_str}"
    );
    sto.push_str("//\n");

    let svc = build_service_with_optional_p3d(tmp.path(), &sto, Vec::new());
    let fasta = format!(">SRC_HUMAN\n{wt_str}");
    let mut q = ConstructAuditQuery::new(&fasta);
    q.include_epistasis = true;
    let rep = svc.audit_construct(&q).expect("src audit");
    let fit = rep.chains[0]
        .construct_fitness
        .as_ref()
        .expect("WT SRC must score fitness via Band-1 exact match");
    assert_eq!(fit.mutated_positions, 0);
    assert!((fit.reference_pct_id - 100.0).abs() < 0.05);
    assert!(fit.delta_e_total.abs() < 1e-4);
    assert_eq!(fit.effect_class, Some(MutationalEffectClass::NearlyNeutral));
    assert!(
        !rep.all_diagnostics()
            .iter()
            .any(|d| d.code.as_str() == "EVOLUTIONARY_FITNESS_DESTABILIZING")
    );
}

#[test]
fn wave4a_req2_domak_3d_bisected_globular_domain_and_controls() {
    // 1. Compact single globular domain (140 aa): bisecting 1..70 severs hydrophobic core contacts.
    let full_seq = parse_res(std::str::from_utf8(&make_diverse_protein(140, 4)).unwrap());
    let full_atoms = build_dense_globular_lobe(140, [0.0, 0.0, 0.0]);
    let mut full_p3d = build_synthetic_precomputed_3d(
        &full_seq,
        full_atoms.clone(),
        CanonicalSpan0::from_raw(0, 140),
    );
    full_p3d.resolved_3d.ensemble.state0.quality_q = vec![92u8; 140];

    let half_seq = &full_seq[..70];
    let half_proj = AtomConstructProjection::build(&full_p3d, half_seq);
    let half_comp =
        evaluate_construct_domain_completeness_domak_3d(&full_p3d, &half_proj, half_seq);
    assert!(
        matches!(
            half_comp,
            DomainCompleteness::TruncatedFold {
                broken_native_contacts,
                native_intra_contacts,
                aligned_domain_cov_pct,
            } if broken_native_contacts >= 15 && native_intra_contacts >= 25 && aligned_domain_cov_pct <= 85
        ),
        "Bisected globular domain (1..70 of 140) must trigger DomainCompleteness::TruncatedFold: {half_comp:?}"
    );

    // Diagnostic emission: TRUNCATED_GLOBULAR_DOMAIN (Warning) + suppresses CLADE_CONSERVATION_PASS.
    let mut ch_half = make_minimal_chain_dto(half_seq);
    ch_half.homolog_count = 40;
    ch_half.neff = Some(20.0);
    let clean_clade = CladeEvalOutcome::Audited {
        cluster_homologs: 40,
        aligned_homologs: 40,
        neff: 20.0,
        aligned_pct_id: 98.0,
        violations: Vec::new(),
        aligned_span: None,
        unaudited_segments: Vec::new(),
    };
    let diags = run_diags_with_completeness(
        &ch_half,
        Some("uniref30_2601"),
        &clean_clade,
        half_comp,
        &RescueTrackOutcome::NotRequested,
        &RescueTrackOutcome::NotRequested,
    );
    assert!(
        diags.iter().any(|d| {
            d.code.as_str() == "TRUNCATED_GLOBULAR_DOMAIN"
                && d.severity == ConstructDiagnosticSeverity::Warning
        }),
        "Expected TRUNCATED_GLOBULAR_DOMAIN warning: {diags:?}"
    );
    assert!(
        !diags
            .iter()
            .any(|d| d.code.as_str() == "CLADE_CONSERVATION_PASS"),
        "TruncatedFold must suppress CLADE_CONSERVATION_PASS: {diags:?}"
    );

    // 2. Split-PDB fragment guard: primary PDB template is only 1..70 (100% matched!), while
    // parallel AFDB disorder track has full-length 1..140 -> MUST still catch TruncatedFold!
    let mut split_pdb = build_synthetic_precomputed_3d(
        half_seq,
        full_atoms[..70].to_vec(),
        CanonicalSpan0::from_raw(0, 70),
    );
    split_pdb.resolved_3d.structure_source = Some(StructureSource::WwPdb);
    split_pdb.resolved_3d.mean_plddt = None;
    split_pdb.resolved_3d.mean_b_factor = Some(20.0);
    split_pdb.resolved_3d.ensemble.state0.quality_q = vec![40u8; 70];
    let mut afdb_p3d =
        build_synthetic_precomputed_3d(&full_seq, full_atoms, CanonicalSpan0::from_raw(0, 140));
    afdb_p3d.resolved_3d.ensemble.state0.quality_q = vec![92u8; 140];
    let afdb_proj = AtomConstructProjection::build(&afdb_p3d, half_seq);
    let mut spine_core =
        PrecomputedChainSpineCore::build(PolypeptideSlice::full_length(half_seq), Some(&split_pdb));
    spine_core.afdb_disorder_track = Some(AfdbDisorderTrack {
        p3d: Arc::new(afdb_p3d),
        projection: afdb_proj,
    });
    let surf_split = AuditMmapSvc::compute_chain_3d_surface_and_contacts_with_spine(
        Some(&split_pdb),
        PolypeptideSlice::full_length(half_seq),
        ConstructCompartmentIntent::Cytosolic,
        &spine_core,
        &[],
    );
    assert!(
        matches!(
            surf_split.domain_completeness,
            DomainCompleteness::TruncatedFold { .. }
        ),
        "Split-PDB fragment must still detect TruncatedFold via parallel full-length AFDB track: {:?}",
        surf_split.domain_completeness
    );
}

#[test]
fn wave4a_req2_domak_3d_intact_multidomain_and_tail_controls() {
    let full_seq = parse_res(std::str::from_utf8(&make_diverse_protein(140, 4)).unwrap());
    let full_atoms = build_dense_globular_lobe(140, [0.0, 0.0, 0.0]);
    let mut full_p3d =
        build_synthetic_precomputed_3d(&full_seq, full_atoms, CanonicalSpan0::from_raw(0, 140));
    full_p3d.resolved_3d.ensemble.state0.quality_q = vec![92u8; 140];

    // 3. Control A: Intact single globular domain -> Complete (zero false positives).
    let intact_proj = AtomConstructProjection::build(&full_p3d, &full_seq);
    let intact_comp =
        evaluate_construct_domain_completeness_domak_3d(&full_p3d, &intact_proj, &full_seq);
    assert_eq!(intact_comp, DomainCompleteness::Complete);

    // 4. Control B: Clean autonomous 2-domain template (two lobes separated by 40 Å -> DOMAK SV >= 50)
    // cropped to lobe 1 (1..100) -> Complete (NO false positive on autonomous domain crop!).
    let two_dom_seq = parse_res(std::str::from_utf8(&make_diverse_protein(210, 6)).unwrap());
    let mut two_dom_atoms = build_dense_globular_lobe(100, [0.0, 0.0, 0.0]);
    // 10-aa extended linker moving +40 Å along X
    for k in 0..10usize {
        let x = 15.0 + ((k + 1) as f32) * 3.8;
        two_dom_atoms.push(place_atom_with_cb([x, 0.0, 0.0]));
    }
    two_dom_atoms.extend(build_dense_globular_lobe(100, [60.0, 0.0, 0.0]));
    let mut two_dom_p3d = build_synthetic_precomputed_3d(
        &two_dom_seq,
        two_dom_atoms,
        CanonicalSpan0::from_raw(0, 210),
    );
    two_dom_p3d.resolved_3d.ensemble.state0.quality_q = vec![92u8; 210];
    let lobe1_seq = &two_dom_seq[..100];
    let lobe1_proj = AtomConstructProjection::build(&two_dom_p3d, lobe1_seq);
    let lobe1_comp =
        evaluate_construct_domain_completeness_domak_3d(&two_dom_p3d, &lobe1_proj, lobe1_seq);
    assert_ne!(
        lobe1_comp,
        DomainCompleteness::TruncatedFold {
            broken_native_contacts: 0,
            native_intra_contacts: 0,
            aligned_domain_cov_pct: 0,
        }
    );
    assert!(
        !matches!(lobe1_comp, DomainCompleteness::TruncatedFold { .. }),
        "Autonomous 2-domain boundary crop must NOT trigger TruncatedFold: {lobe1_comp:?}"
    );

    // 5. Control C: Single globular domain (1..120, pLDDT=92) + disordered tail (121..160, pLDDT=40)
    // trimmed to globular core 1..120 -> Complete (NO false positive on disordered tail trim!).
    let tail_seq = parse_res(std::str::from_utf8(&make_diverse_protein(160, 7)).unwrap());
    let mut tail_atoms = build_dense_globular_lobe(120, [0.0, 0.0, 0.0]);
    for k in 0..40usize {
        tail_atoms.push(place_atom_with_cb([20.0 + (k as f32) * 3.8, 25.0, 25.0]));
    }
    let mut tail_p3d =
        build_synthetic_precomputed_3d(&tail_seq, tail_atoms, CanonicalSpan0::from_raw(0, 160));
    let mut q_track = vec![92u8; 120];
    q_track.extend(std::iter::repeat_n(40u8, 40));
    tail_p3d.resolved_3d.ensemble.state0.quality_q = q_track;
    let core_only = &tail_seq[..120];
    let tail_proj = AtomConstructProjection::build(&tail_p3d, core_only);
    let tail_comp =
        evaluate_construct_domain_completeness_domak_3d(&tail_p3d, &tail_proj, core_only);
    assert!(
        !matches!(tail_comp, DomainCompleteness::TruncatedFold { .. }),
        "Disordered tail trim must NOT trigger TruncatedFold: {tail_comp:?}"
    );
}

#[test]
fn wave4a_req3_uniform_deep_clade_gate_serp_mi_apc_and_twilight_zone() {
    // 1. Shallow clade (Neff = 2.0, rows = 2) gates SERp identically to PROSS (`INV-W4A-7`).
    let fx = build_partial_domain_rescue_fixture();
    let dag1_slice = PolypeptideSlice::full_length(&fx.dag1);
    let surf = AuditMmapSvc::compute_chain_3d_surface_and_contacts(
        Some(&fx.partial_p3d),
        dag1_slice,
        ConstructCompartmentIntent::Cytosolic,
        &[],
    );
    let mut shallow_clade = fx.full_clade.clone();
    shallow_clade.neff = 2.0;
    let mut shallow_hoisted = fx.full_hoisted.clone();
    shallow_hoisted.sampled_rows = 2;

    let (rep, pross_abs, serp_abs) =
        AuditMmapSvc::evaluate_construct_rescue_report_with_3d_and_abstention(
            dag1_slice,
            &shallow_clade,
            &shallow_hoisted,
            &RescueEval3dContext {
                precomputed_3d: Some(&fx.partial_p3d),
                cached_active_hse: surf.cached_active_hse.as_deref(),
                projection: surf.projection.as_ref(),
                quaternary_interface_mask: None,
                cofactor_pocket_mask: None,
                construct_topology_exclude_mask: Some(surf.construct_topo_mask.as_ref()),
                atom_topology_exclude_mask: Some(surf.atom_topo_mask.as_ref()),
                metal_coordinated_construct_positions: None,
                intent: ConstructCompartmentIntent::Cytosolic,
                fold_authority: None,
                antibody_ig_v: false,
                topology_class: crate::chain_eval::ChainTopologyClass::Globular,
                active_vault_name: None,
                mpnn_models: None,
                raw_non_titratable_cys_masked: surf.raw_non_titratable_cys_masked,
            },
            (8, 4),
        );
    assert!(rep.serp_patches.is_empty());
    assert_eq!(
        pross_abs,
        Some(ProssRescueAbstention::ShallowClade {
            clade_neff: 2.0,
            sampled_rows: 2,
        })
    );
    assert_eq!(
        serp_abs,
        Some(SerpRescueAbstention::ShallowClade {
            clade_neff: 2.0,
            sampled_rows: 2,
        })
    );

    // Vault-aware SERP_RESCUE_SKIPPED: omits 'uniref30_2601' when already targeting uniref30_2601.
    let ch = make_minimal_chain_dto(&fx.dag1);
    let serp_skip = RescueTrackOutcome::Skipped(SerpRescueAbstention::ShallowClade {
        clade_neff: 2.0,
        sampled_rows: 2,
    });
    let pross_skip = RescueTrackOutcome::Skipped(ProssRescueAbstention::ShallowClade {
        clade_neff: 2.0,
        sampled_rows: 2,
    });
    let diags_sprot = run_diags_with_completeness(
        &ch,
        Some("sprot2503"),
        &CladeEvalOutcome::NoCluster,
        DomainCompleteness::NotApplicable,
        &pross_skip,
        &serp_skip,
    );
    let serp_sprot_msg = &diags_sprot
        .iter()
        .find(|d| d.code.as_str() == "SERP_RESCUE_SKIPPED")
        .expect("SERP_RESCUE_SKIPPED on sprot2503")
        .message;
    assert!(serp_sprot_msg.contains("uniref30_2601"));

    let diags_u30 = run_diags_with_completeness(
        &ch,
        Some("uniref30_2601"),
        &CladeEvalOutcome::NoCluster,
        DomainCompleteness::NotApplicable,
        &pross_skip,
        &serp_skip,
    );
    let serp_u30_msg = &diags_u30
        .iter()
        .find(|d| d.code.as_str() == "SERP_RESCUE_SKIPPED")
        .expect("SERP_RESCUE_SKIPPED on uniref30_2601")
        .message;
    assert!(
        !serp_u30_msg.contains("uniref30_2601"),
        "uniref30_2601 vault must not self-recommend uniref30_2601: {serp_u30_msg}"
    );
}

#[test]
fn wave4a_req3_twilight_zone_and_shallow_mi_apc_gate() {
    let ch = make_minimal_chain_dto(&parse_res(
        std::str::from_utf8(&make_diverse_protein(60, 9)).unwrap(),
    ));

    // 2. Twilight-zone 28.9%-id 2-sequence match fails closed to ShallowClade(TwilightZoneShallowClade)
    // across BOTH MatureRaw and CroppedCore, never emitting CLADE_CONSERVATION_PASS or "<= 1.5".
    let twilight = CladeEvalOutcome::from_alignment(
        CladeAlignmentStats {
            aligned_cols: 60,
            aligned_pct_id: 28.9,
            cluster_homologs: 2,
            aligned_homologs: 2,
            aligned_neff: 2.0,
        },
        Vec::new(),
    );
    assert!(matches!(
        twilight,
        CladeEvalOutcome::ShallowClade {
            reason: ShallowCladeReason::TwilightZoneShallowClade,
            ..
        }
    ));
    let twilight_diags = run_diags_with_completeness(
        &ch,
        Some("uniref30_2601"),
        &twilight,
        DomainCompleteness::NotApplicable,
        &RescueTrackOutcome::NotRequested,
        &RescueTrackOutcome::NotRequested,
    );
    assert!(
        !twilight_diags
            .iter()
            .any(|d| d.code.as_str() == "CLADE_CONSERVATION_PASS")
    );
    let clade_skip = twilight_diags
        .iter()
        .find(|d| d.code.as_str() == "CLADE_CONSERVATION_SKIPPED")
        .expect("CLADE_CONSERVATION_SKIPPED");
    assert!(
        !clade_skip.message.contains("<= 1.5"),
        "Twilight-zone Neff=2.0 skip must NOT claim '<= 1.5': {}",
        clade_skip.message
    );
    assert!(clade_skip.message.contains("28.9%"));
    assert!(
        twilight_diags
            .iter()
            .any(|d| d.code.as_str() == "EPISTASIS_FITNESS_SKIPPED")
    );

    // CroppedCore parity: an Evaluated twilight-zone clade that drops its only violation on crop
    // MUST also degrade to ShallowClade(TwilightZoneShallowClade).
    let fake_viol = ConstructColumnViolationDto {
        query_pos_1based: Some(super::fixtures::cpos(5)),
        centroid_col_1based: pvault_core::types::CentroidCol1::new(5).unwrap(),
        conserved_residue: "W".to_owned(),
        actual_residue: Some("P".to_owned()),
        defect_kind: ConstructDefectKind::Substituted,
        shannon_entropy_bits: 0.1,
        clade_occupancy: 0.95,
        in_cofactor_contact: false,
        severity_tier: pvault_query::reader::ViolationSeverityTier::CladeDivergenceInfo,
        domain_attribution: None,
    };
    let twilight_with_viol = CladeEvalOutcome::from_alignment(
        CladeAlignmentStats {
            aligned_cols: 60,
            aligned_pct_id: 28.9,
            cluster_homologs: 2,
            aligned_homologs: 2,
            aligned_neff: 2.0,
        },
        vec![fake_viol],
    );
    let cropped_twilight = twilight_with_viol.for_cropped_span(cspan(20, 60));
    assert!(matches!(
        cropped_twilight,
        CladeEvalOutcome::ShallowClade {
            reason: ShallowCladeReason::TwilightZoneShallowClade,
            ..
        }
    ));
}

#[test]
fn wave4a_req3_shallow_2seq_cluster_suppresses_mi_apc_couplings() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let s1 = std::str::from_utf8(&make_diverse_protein(60, 8))
        .unwrap()
        .to_owned();
    let mut s2_bytes = s1.as_bytes().to_vec();
    for idx in (0..60).step_by(3) {
        s2_bytes[idx] = if s2_bytes[idx] == b'A' { b'G' } else { b'A' };
    }
    let s2 = std::str::from_utf8(&s2_bytes).unwrap();
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID SHALLOW_2\n#=GF AC PF99003.1\nSEQ1/1-60  {s1}\nSEQ2/1-60  {s2}\n//\n"
    );
    let svc = build_service_with_optional_p3d(tmp.path(), &sto, Vec::new());
    let fasta = format!(">shallow_q\n{s1}");
    let mut q = ConstructAuditQuery::new(&fasta);
    q.include_epistasis = true;
    let rep_shallow = svc.audit_construct(&q).expect("shallow audit");
    if let Some(ep) = &rep_shallow.chains[0].epistasis {
        assert!(
            ep.top_couplings.is_empty(),
            "2-sequence shallow cluster (Neff < 5.0) must emit empty top_couplings: {:?}",
            ep.top_couplings
        );
    }
    assert!(DeepCladeEvidence::try_new(2.0, 2).is_none());
}

#[test]
fn wave4a_req4_epistasis_top_couplings_construct_1based_and_fusion_rebase() {
    let cid = ClusterId::new(9).expect("cid");
    let centroid_len = 260usize;
    let construct_len = 200usize;
    // Construct residue `q0` (0..200) maps to centroid col `20 + q0` (20..220),
    // leaving centroid cols `0..20` and `220..260` unmapped.
    let aligned_query_cols: Vec<Option<CentroidCol0>> = (0..construct_len)
        .map(|q0| CentroidCol0::new(u16::try_from(20 + q0).unwrap()))
        .collect();
    let raw_report = ColumnEpistasisReport {
        cluster_id: cid,
        evaluated_seqs: 120,
        active_columns: 12,
        coordinate_frame: EpistasisCoordinateFrame::Centroid,
        top_couplings: vec![
            ColumnEpistasisCoupling {
                col_i: EpistasisColIndex::from_centroid_col0(CentroidCol0::new(5).unwrap()),
                col_j: EpistasisColIndex::from_centroid_col0(CentroidCol0::new(50).unwrap()),
                raw_mi_bits: 0.9,
                mi_apc_bits: 0.8,
                distance_angstroms: Some(5.0),
            },
            ColumnEpistasisCoupling {
                col_i: EpistasisColIndex::from_centroid_col0(CentroidCol0::new(30).unwrap()),
                col_j: EpistasisColIndex::from_centroid_col0(CentroidCol0::new(247).unwrap()),
                raw_mi_bits: 0.85,
                mi_apc_bits: 0.75,
                distance_angstroms: Some(6.0),
            },
            ColumnEpistasisCoupling {
                col_i: EpistasisColIndex::from_centroid_col0(CentroidCol0::new(25).unwrap()),
                col_j: EpistasisColIndex::from_centroid_col0(CentroidCol0::new(100).unwrap()),
                raw_mi_bits: 0.7,
                mi_apc_bits: 0.65,
                distance_angstroms: Some(5.5),
            },
        ],
    };

    // Cluster-only report retains Centroid 0-based coordinates.
    assert_eq!(
        raw_report.coordinate_frame,
        EpistasisCoordinateFrame::Centroid
    );
    assert_eq!(
        raw_report.top_couplings[1]
            .col_j
            .as_centroid_col0(raw_report.coordinate_frame)
            .expect("centroid col")
            .get(),
        247
    );

    // Construct projection drops both unmapped pairs (col 5 & col 247) and projects (25, 100)
    // to 1-based construct coordinates (6, 81) where 1 <= col_i < col_j <= 200.
    let mut projected =
        raw_report.project_to_construct_1based(centroid_len, &aligned_query_cols, 0);
    assert_eq!(
        projected.coordinate_frame,
        EpistasisCoordinateFrame::Construct
    );
    assert_eq!(projected.top_couplings.len(), 1);
    let pair = &projected.top_couplings[0];
    assert_eq!(
        pair.col_i
            .as_construct_pos1(projected.coordinate_frame)
            .unwrap()
            .get(),
        6
    );
    assert_eq!(
        pair.col_j
            .as_construct_pos1(projected.coordinate_frame)
            .unwrap()
            .get(),
        81
    );
    assert!(pair.col_i.raw() >= 1 && pair.col_i.raw() < pair.col_j.raw());
    assert!(usize::from(pair.col_j.raw()) <= construct_len);

    // Bifurcated N-terminal fusion (+50 aa partner) shifts construct couplings into expressed frame.
    projected.shift_construct_positions(50);
    assert_eq!(projected.top_couplings[0].col_i.raw(), 56);
    assert_eq!(projected.top_couplings[0].col_j.raw(), 131);
}

#[test]
fn wave4a_req5_chimera_composite_3d_domains_p1d_fallback_and_full_g4s_linker() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // Construct synthetic 2-domain chimera: DomA (160 aa) - (GGGGS)3 (15 aa) - DomB (76 aa).
    // Cluster 1 = DomA (linked to PDB 1GFA_A).
    // Cluster 2 = 2x tandem repeat of DomB (152 aa, NO direct .p3djoin link to 1UBQ_A!),
    // while .p3d contains monomeric 1UBQ_A (76 aa) discoverable via bounded .p3d.p1d fallback.
    // No .pdom sidecar is attached -> `domains[]` and `inter_domain_linkers` MUST still populate!
    let dom_a_bytes = make_diverse_protein(160, 11);
    let dom_b_bytes = make_diverse_protein(76, 17);
    let dom_a_str = std::str::from_utf8(&dom_a_bytes).unwrap();
    let dom_b_str = std::str::from_utf8(&dom_b_bytes).unwrap();
    let mut dom_b_tandem = String::with_capacity(152);
    dom_b_tandem.push_str(dom_b_str);
    dom_b_tandem.push_str(dom_b_str);

    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID DOM_A_CLU\n#=GF AC PF99101.1\n");
    let _ = writeln!(sto, "P99101/1-160     {dom_a_str}");
    for i in 0..8usize {
        let mut m = dom_a_bytes.clone();
        m[i * 5] = if m[i * 5] == b'A' { b'S' } else { b'A' };
        let _ = writeln!(
            sto,
            "P99101_M{i}/1-160  {}",
            std::str::from_utf8(&m).unwrap()
        );
    }
    sto.push_str("//\n# STOCKHOLM 1.0\n#=GF ID DOM_B_TANDEM\n#=GF AC PF99102.1\n");
    // Unlinked tandem centroid (does NOT share accession with 1UBQ_A)
    let _ = writeln!(sto, "Q99102/1-152     {dom_b_tandem}");
    for i in 0..8usize {
        let mut m = dom_b_tandem.as_bytes().to_vec();
        m[i * 7] = if m[i * 7] == b'A' { b'T' } else { b'A' };
        let _ = writeln!(
            sto,
            "Q99102_M{i}/1-152  {}",
            std::str::from_utf8(&m).unwrap()
        );
    }
    sto.push_str("//\n");

    let dom_a_res = parse_res(dom_a_str);
    let dom_b_res = parse_res(dom_b_str);
    let atoms_a = synthesize_compact_globular_backbone(&dom_a_res);
    let atoms_b = synthesize_compact_globular_backbone(&dom_b_res);
    let p3d_a = build_synth_p3d_chain(
        "1GFA_A",
        Some("P99101"),
        &dom_a_res,
        &atoms_a,
        StructureSource::WwPdb,
        vec![36u8; dom_a_res.len()],
    );
    // Monomeric 1UBQ_A has NO secondary accession matching Q99102 -> requires .p3d.p1d fallback!
    let p3d_b = build_synth_p3d_chain(
        "1UBQ_A",
        Some("P0CG48"),
        &dom_b_res,
        &atoms_b,
        StructureSource::WwPdb,
        vec![36u8; dom_b_res.len()],
    );

    let svc = build_service_with_optional_p3d(tmp.path(), &sto, vec![p3d_a, p3d_b]);

    // Case 1: Full (GGGGS)3 (15 aa) chimera -> both domains in domains[] + projected_domains[],
    // and full 15-aa linker span 161..=175 preserved (no ±4 aa flank-slack truncation!).
    let chimera_g4s3 = format!(">GFP_G4S3_Ubq\n{dom_a_str}GGGGSGGGGSGGGGS{dom_b_str}");
    let q3 = ConstructAuditQuery::new(&chimera_g4s3);
    let rep3 = svc.audit_construct(&q3).expect("chimera g4s3 audit");
    let ch3 = &rep3.chains[0];
    let surf3 = ch3.surface_audit.as_ref().expect("composite surface audit");
    assert_eq!(
        surf3.projected_domains.len(),
        2,
        "Composite 3D must admit both DomA and DomB (via .p3d.p1d fallback): {:?}",
        surf3.projected_domains
    );
    assert_eq!(surf3.projected_domains[0].template_accession, "1GFA_A");
    assert_eq!(surf3.projected_domains[1].template_accession, "1UBQ_A");
    assert_eq!(
        surf3.projected_domains[0].query_span,
        cspan(1, 160),
        "DomA projected span must tighten to mapped residues without linker bleed"
    );
    assert_eq!(
        surf3.projected_domains[1].query_span,
        cspan(176, 251),
        "DomB projected span must tighten to mapped residues without linker bleed"
    );
    assert_eq!(
        ch3.domains.len(),
        2,
        "domains[] must be populated from composite 3D when .pdom is absent: {:?}",
        ch3.domains
    );
    assert!(
        ch3.inter_domain_linkers
            .iter()
            .any(|l| l.span == cspan(161, 175) && l.sequence == "GGGGSGGGGSGGGGS"),
        "Full 15-aa (GGGGS)3 inter-domain linker (161..=175) must be reported: {:?}",
        ch3.inter_domain_linkers
    );

    // Case 2: Short (GGGGS)2 (10 aa) chimera control -> full 10-aa linker (161..=170) preserved!
    let chimera_g4s2 = format!(">GFP_G4S2_Ubq\n{dom_a_str}GGGGSGGGGS{dom_b_str}");
    let q2 = ConstructAuditQuery::new(&chimera_g4s2);
    let rep2 = svc.audit_construct(&q2).expect("chimera g4s2 audit");
    let ch2 = &rep2.chains[0];
    assert_eq!(ch2.domains.len(), 2);
    assert!(
        ch2.inter_domain_linkers
            .iter()
            .any(|l| l.span == cspan(161, 170) && l.sequence == "GGGGSGGGGS"),
        "Full 10-aa (GGGGS)2 inter-domain linker (161..=170) must be reported: {:?}",
        ch2.inter_domain_linkers
    );
}

#[test]
fn wave4a_req1_band2_rejects_short_motif_overlap_and_never_downgrades_centroid() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // 1. Short semi-global motif overlap guard (`INV-W1C-2` >= 75% pairwise coverage):
    //    Query (120 aa) has 1 internal deletion + 2 conserved substitutions vs. centroid (121 aa,
    //    ~97.5% id), while a fuzzy-length decoy member (122 aa) shares ONLY a 20-aa identical motif
    //    with the query (100% local identity over 20/122 = 16% coverage). Band 2 MUST reject the
    //    decoy, and `evaluate_construct_relative_to_parent_glocal` must NOT short-circuit to 0 ΔE!
    let mut cent_bytes = make_diverse_protein(121, 41);
    cent_bytes[30] = b'W';
    cent_bytes[31] = b'Y';
    let cent_str = std::str::from_utf8(&cent_bytes).unwrap();

    // Query deletes position 60 (1 internal indel) and mutates 30 (W->D) & 31 (Y->P).
    let mut query_bytes = Vec::with_capacity(120);
    query_bytes.extend_from_slice(&cent_bytes[..60]);
    query_bytes.extend_from_slice(&cent_bytes[61..]);
    query_bytes[30] = b'D';
    query_bytes[31] = b'P';
    let query_str = std::str::from_utf8(&query_bytes).unwrap();

    // Decoy member (122 aa): completely unrelated except for an exact 20-aa substring copied from query[0..20].
    let mut decoy_bytes = make_diverse_protein(122, 99);
    decoy_bytes[100..120].copy_from_slice(&query_bytes[0..20]);
    let decoy_str = std::str::from_utf8(&decoy_bytes).unwrap();

    // Lower-identity fuzzy member (122 aa, ~91% id with 2 internal indels) must NOT override
    // the higher-identity ~97.5% centroid either!
    let mut low_fuzzy_aligned = cent_bytes.clone();
    low_fuzzy_aligned.push(b'G');
    for col in [5, 12, 22, 40, 48, 70, 80, 90, 100, 110] {
        low_fuzzy_aligned[col] = if low_fuzzy_aligned[col] == b'A' {
            b'V'
        } else {
            b'A'
        };
    }
    let low_fuzzy_str = std::str::from_utf8(&low_fuzzy_aligned).unwrap();

    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID BAND2_GUARD\n#=GF AC PF99201.1\n");
    let _ = writeln!(sto, "CENT_REF/1-121      {cent_str}-");
    let _ = writeln!(sto, "MOTIF_DECOY/1-122   {decoy_str}");
    let _ = writeln!(sto, "LOW_FUZZY/1-122     {low_fuzzy_str}");
    for i in 0..16usize {
        let mut mem = cent_bytes.clone();
        let r = make_diverse_protein(121, 5000 + i);
        for col in 0..121usize {
            if col != 30 && col != 31 && (col + i) % 5 == 0 {
                mem[col] = r[col];
            }
        }
        let _ = writeln!(
            sto,
            "CLADE_M{i:02}/1-121      {}-",
            std::str::from_utf8(&mem).unwrap()
        );
    }
    sto.push_str("//\n");

    let svc = build_service_with_optional_p3d(tmp.path(), &sto, Vec::new());
    let fasta = format!(">mut_q\n{query_str}");
    let mut q = ConstructAuditQuery::new(&fasta);
    q.include_epistasis = true;
    q.cluster_selector = Some(pvault_query::reader::ClusterSelector::ById(
        ClusterId::new(0).expect("cid0"),
    ));
    let rep = svc.audit_construct(&q).expect("band2 guard audit");
    let fit = rep.chains[0]
        .construct_fitness
        .as_ref()
        .expect("centroid-anchored fitness scored");
    assert_eq!(
        fit.reference_accession.as_deref(),
        Some("CENT_REF/1-121"),
        "Band 2 must keep higher-identity CENT_REF rather than downgrading to MOTIF_DECOY or LOW_FUZZY: {fit:?}"
    );
    assert!(
        fit.mutated_positions >= 3 && fit.delta_e_total < -1.0,
        "Short motif decoy must NEVER zero out real mutations or ΔE: {fit:?}"
    );

    // Direct core check: `evaluate_construct_relative_to_parent_glocal` never short-circuits a
    // partial 20-aa motif overlap to ΔE = 0.0 / NearlyNeutral.
    let cid = ClusterId::new(0).expect("cid0");
    let (_prof, hoisted) = svc
        .build_hoisted_epistasis_table_with_clade_and_given_3d(cid, None, 16, 8, None)
        .expect("hoisted");
    let partial_fit = hoisted
        .evaluate_construct_relative_to_parent_glocal(&parse_res(query_str), &parse_res(decoy_str));
    assert!(
        partial_fit.delta_e_total != 0.0
            || partial_fit.effect_class != Some(MutationalEffectClass::NearlyNeutral),
        "Partial 20-aa motif overlap must NOT short-circuit evaluate_construct_relative_to_parent_glocal to 0 ΔE / NearlyNeutral: {partial_fit:?}"
    );
}
