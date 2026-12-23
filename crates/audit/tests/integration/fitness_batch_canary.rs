//! Wave 1 PR 3 (`audit-fitness-and-batch-anchor`) Deterministic Canary & Regression Suite.
//!
//! Verifies all Seam 3 fitness, batch WT MPNN anchoring, `ParentAnchored` dual-path alignment
//! projection, DMS locked-window diagnostics, and Coherence Rules 35–36 end-to-end:
//! 1. Mode-1 / Mode-2 unscored parent mutation finalizer (`HBB E7V`-style flank mutation at both
//!    `< 75%` `DomainScoped` and `>= 75%` `WholeCargo`-eligible partial MSA coverage): delegates
//!    to full-coverage 3D `Mpnn3dOnly`, abstains with `PARENT_MUTATIONS_OUTSIDE_SCORED_DOMAIN`
//!    when 3D is absent or partial (`10..=147`), and scopes mixed `E7V + in-domain` mutations to
//!    `DomainScoped` without inflating coverage.
//! 2. In-domain deletion + out-of-domain flank substitution & neutral in-domain + flank mutation
//!    preserve scoring and pass Coherence Rules 23 and 35.
//! 3. Batch WT `mpnn_3d_delta_e` anchoring (`MsaPlusMpnn3d` + `Mpnn3dOnly` + non-finite fail-closed)
//!    and Coherence Rule 36 (`BatchWtMpnnNotZero`).
//! 4. `TP53 P72R` (`RMPEAAPPVAPAPA`) vs oncogenic `R175H` on a diverged centroid with proline-rich
//!    repeat indel across `ContextualParent`, `ForcedVariantParent`, 3-construct `Auto`, leading-
//!    empty `Auto`, and end-to-end `audit_construct` (parent-anchored `primary_edit` reanchoring).
//! 5. True 1-aa/3-aa deletions & insertions, compensating 1-del + 1-ins same-length variants, and
//!    short-domain `< 90%` conservative ortholog fallback parity.
//! 6. Locked DMS window (`window_cols > 0`, `top_single_mutants.is_empty()`) emitting
//!    `AuditSkippedCode::DmsSkipped` while satisfying `COH-DMS-LOCK-4`.

use super::common::{
    check_report_invariants as check_report_coherence, cpos, make_experimental_p3d_chain,
    mutate_ascii, parse_res,
};
use pvault_audit::{AuditSkippedCode, ConstructAuditQuery, VaultAuditExt};
use pvault_core::biophysics::pvvep::{SyntheticPvvep08Spec, build_synthetic_pvvep08_buf};
use pvault_core::epistasis::{
    ApcMiInitMode, BatchEvalOptions, BatchParentPolicy, BatchRankingMode, ColumnEpistasisReport,
    ConstructFitnessSummary, EpistasisCoordinateFrame, FitnessScope, FitnessSource,
    HoistedClusterEpistasisTable, HoistedEpistasisBuildInput, MutationalEffectClass,
    NON_GAP_BITMASK_SLOT, ParentCentroidProjection, ParentMediatedProjectionMode,
    ParentMediatedProjectionOutcome, ParentMediatedProjectionRequest, SampledRowBitmask,
    project_candidate_via_parent_to_centroid_pairs_into,
};
use pvault_core::search::AlignerScratch;
use pvault_core::types::{ClusterId, ConstructSpan1, Residue, TopologyMode};
use pvault_query::reader::VaultReader;
use pvault_query::service::{CANONICAL_VEP_MODEL_FILENAME, MappedPvvepModel, VaultService};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader, StructureVaultWriter};
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::fmt::Write as _;
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

/// 147-aa human hemoglobin subunit beta (`HBB` / `P68871`, Sickle Cell `E7V` at 1-based pos 7).
const HBB_HUMAN_147: &str = concat!(
    "MVHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKVKAHGKKVLGAFSDGLAHLD",
    "NLKGTFATLSELHCDKLHVDPENFRLLGNVLVCVLAHHFGKEFTPPVQAAYQKVVAGVANALAHKYH"
);

/// 220-aa TP53-derived segment retaining the canonical `RMPEAAPPVAPAPA` proline-rich repeat
/// (positions 65..=78 with `P72` at 1-based pos 72) and DNA-binding core (`R175` at 1-based pos 175).
const TP53_CORE_220: &str = concat!(
    "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGPDEAPRMPEAAPPVAPAPAAP",
    "TPAAPAPAPSWPLSSSVPSQKTYQGSYGFRLGFLHSGTAKSVTCTYSPALNKMFCQLAKTCPVQLWVDSTPPPGTRVRAM",
    "AIYKQSQHMTEVVRRCPHHERCSDSDGLAPPQHLIRVEGNLRVEYLDDRNTFRHSVVVPY"
);

fn write_nonuniform_tiny_pvvep_model(dir: &Path) -> Arc<MappedPvvepModel> {
    let models_dir = dir.join("models");
    std::fs::create_dir_all(&models_dir).expect("mkdir models");
    let buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec::default());
    let path = models_dir.join(CANONICAL_VEP_MODEL_FILENAME);
    std::fs::write(&path, buf.as_bytes()).expect("write synthetic pvvep08");
    Arc::new(MappedPvvepModel::open(&path).expect("open synthetic pvvep08"))
}

fn make_cluster_stockholm(
    id: &str,
    ac: &str,
    centroid: &str,
    n_members: usize,
    locked_cols: &[usize],
) -> String {
    let mut sto = format!("# STOCKHOLM 1.0\n#=GF ID   {id}\n#=GF AC   {ac}\n");
    let _ = writeln!(sto, "{id}_CENT/1-{} {centroid}", centroid.len());
    let alt_aa = *b"ADEKLQSTVN";
    for m in 0..n_members {
        let mut bytes = centroid.as_bytes().to_vec();
        for (pos, slot) in bytes.iter_mut().enumerate() {
            if locked_cols.contains(&pos) {
                continue;
            }
            if (pos + m * 5) % 4 == 0 {
                let candidate = alt_aa[(pos + m * 3) % alt_aa.len()];
                if candidate == *slot {
                    *slot = alt_aa[(pos + m * 3 + 1) % alt_aa.len()];
                } else {
                    *slot = candidate;
                }
            }
        }
        let seq = String::from_utf8(bytes).expect("utf8");
        let _ = writeln!(sto, "{id}_M{m:02}/1-{} {seq}", seq.len());
    }
    sto.push_str("//\n");
    sto
}

fn build_fixture_service(
    dir: &Path,
    sto: &str,
    p3d_chains: Vec<(&str, Option<&str>, &str)>,
    vep_model: Option<Arc<MappedPvvepModel>>,
) -> VaultService<LocalMmapStorage> {
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
        .expect("parse sto");
    let pv_path = dir.join("canary.pvault");
    writer.finish(&pv_path).expect("finish pv");

    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&pv_path).expect("open pv")).expect("reader"),
    );

    let p3d_reader = if p3d_chains.is_empty() {
        None
    } else {
        let p3d_path = dir.join("canary.p3d");
        let mut pw = StructureVaultWriter::new();
        for (acc, sec, seq_str) in p3d_chains {
            pw.add_chain(make_experimental_p3d_chain(acc, sec, seq_str, 1.8))
                .expect("append p3d");
        }
        pw.finish(&p3d_path).expect("finish p3d");
        Some(Arc::new(
            StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("open p3d"))
                .expect("p3d reader"),
        ))
    };

    let mut svc = VaultService::new(reader);
    if let Some(pr) = p3d_reader {
        svc = svc.with_structure_vault(pr);
        svc.prewarm_p3d_join_index();
    }
    if let Some(model) = vep_model {
        svc = svc.with_vep_model(model);
    }
    svc
}

fn build_synthetic_hoisted_table(
    centroid: &[Residue],
    msa_rows: &[Vec<Residue>],
    locked_cols: &[usize],
) -> HoistedClusterEpistasisTable {
    let n_cols = centroid.len();
    let n_rows = msa_rows.len().min(1024);
    let mut masks = vec![[SampledRowBitmask::default(); 21]; n_cols];
    let mut counts = vec![[0u32; 20]; n_cols];
    for (row_idx, row) in msa_rows.iter().take(n_rows).enumerate() {
        let word = row_idx >> 6;
        let bit = 1u64 << (row_idx & 63);
        for (col, &aa) in row.iter().enumerate().take(n_cols) {
            let aa_idx = aa.as_usize();
            if aa_idx < 20 {
                masks[col][aa_idx].0[word] |= bit;
                masks[col][NON_GAP_BITMASK_SLOT].0[word] |= bit;
                counts[col][aa_idx] += 1;
            }
        }
    }
    let mut dms = vec![[0.0_f32; 20]; n_cols];
    let mut uc = vec![false; n_cols];
    let mut dom = Vec::with_capacity(n_cols);
    let denom = (n_rows as f32) + 20.0;
    for col in 0..n_cols {
        let wt = centroid[col];
        let wt_idx = wt.as_usize().min(19);
        let p_wt = ((counts[col][wt_idx] as f32) + 1.0) / denom;
        let is_locked = locked_cols.contains(&col);
        uc[col] = is_locked;
        dom.push(wt);
        for aa_idx in 0..20 {
            if aa_idx == wt_idx {
                dms[col][aa_idx] = 0.0;
            } else if is_locked {
                dms[col][aa_idx] = -6.5;
            } else {
                let p_alt = ((counts[col][aa_idx] as f32) + 1.0) / denom;
                dms[col][aa_idx] = (p_alt / p_wt).log2();
            }
        }
    }
    let report = ColumnEpistasisReport {
        cluster_id: ClusterId::new(1).expect("cid"),
        evaluated_seqs: u32::try_from(n_rows).expect("rows"),
        active_columns: 0,
        coordinate_frame: EpistasisCoordinateFrame::Centroid,
        top_couplings: Vec::new(),
    };
    HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
        centroid_residues: centroid.to_vec(),
        sampled_rows: u16::try_from(n_rows).expect("rows"),
        effective_neff: n_rows as f32,
        col_residue_masks: masks,
        dms_delta_e: dms,
        ultraconserved_flags: uc,
        dominant_residues: dom,
        epistasis_report: report,
        apc_init: ApcMiInitMode::DeferUntilGatingResolved,
    })
}

// ============================================================================
// 1. Mode-1 / Mode-2 Unscored Parent Mutation Finalizer (HBB E7V Canaries)
// ============================================================================

fn verify_hbb_e7v_regime_full_and_absent_3d(label: &str, msa_slice: &str, hbb_e7v: &str) {
    let tmp = tempfile::tempdir().expect("tempdir");
    let models = write_nonuniform_tiny_pvvep_model(tmp.path());
    // Shorter homolog centroid (`HBB_PART_CENT`) covers only `msa_slice` (excluding residue 7),
    // while `>P68871` query header resolves full-length `7K4M_D` (100% coverage, covering pos 7).
    let sto = make_cluster_stockholm("HBB_PART", "PF99301.1", msa_slice, 24, &[20, 40]);
    let fasta_e7v = format!(">P68871\n{hbb_e7v}");

    // Case A: Full-coverage 3D template (covers residue 7 at 100%) -> delegates cleanly to Pvvep3dOnly.
    let svc_full_3d = build_fixture_service(
        tmp.path(),
        &sto,
        vec![("7K4M_D", Some("P68871"), HBB_HUMAN_147)],
        Some(Arc::clone(&models)),
    );
    let mut q = ConstructAuditQuery::new(&fasta_e7v);
    q.parent = Some(HBB_HUMAN_147);
    q.include_epistasis = true;
    let rep_3d = svc_full_3d.audit_construct(&q).expect("audit full 3d");
    assert_eq!(
        rep_3d.chains[0]
            .surface_audit
            .as_ref()
            .and_then(|s| s.template_coverage_pct),
        Some(100),
        "[{label}] full-length 7K4M_D must resolve at 100% coverage covering residue 7"
    );
    let fit_3d = rep_3d.chains[0]
        .construct_fitness
        .as_ref()
        .unwrap_or_else(|| {
            panic!(
                "[{label}] expected 3D Pvvep3dOnly delegation when 7K4M_D covers pos 7; skipped={:?}, conflicts={:?}, tmpl={:?}",
                rep_3d.skipped, rep_3d.conflicts, rep_3d.chains[0].surface_audit
            )
        });
    assert!(
        matches!(
            fit_3d.fitness_source,
            Some(FitnessSource::PvvepDual3dEvo | FitnessSource::Pvvep3dOnly)
        ),
        "[{label}] must score via PVVEP07 (PvvepDual3dEvo or Pvvep3dOnly), got {:?}",
        fit_3d.fitness_source
    );
    assert!(
        fit_3d.delta_e_total.is_finite(),
        "[{label}] delegated 3D Pvvep3dOnly must score finite ΔE on E7V, got {}",
        fit_3d.delta_e_total
    );
    assert!(
        check_report_coherence(&rep_3d).is_empty(),
        "[{label}] full-3D delegated report must satisfy all coherence rules: {:?}",
        check_report_coherence(&rep_3d)
    );

    // Case B: NO 3D template -> abstains cleanly with PARENT_MUTATIONS_OUTSIDE_SCORED_DOMAIN.
    let tmp_no3d = tempfile::tempdir().expect("tempdir no3d");
    let svc_no_3d = build_fixture_service(tmp_no3d.path(), &sto, vec![], Some(models));
    let rep_no3d = svc_no_3d.audit_construct(&q).expect("audit no 3d");
    assert!(
        rep_no3d.chains[0].construct_fitness.is_none(),
        "[{label}] must abstain (construct_fitness == None) instead of fake 0.0 / nearly_neutral"
    );
    assert!(
        rep_no3d
            .skipped
            .iter()
            .any(|s| s.code == AuditSkippedCode::ParentMutationsOutsideScoredDomainSkipped),
        "[{label}] must emit PARENT_MUTATIONS_OUTSIDE_SCORED_DOMAIN: {:?}",
        rep_no3d.skipped
    );
    assert!(
        check_report_coherence(&rep_no3d).is_empty(),
        "[{label}] no-3D abstained report must pass coherence: {:?}",
        check_report_coherence(&rep_no3d)
    );
}

fn verify_hbb_e7v_regime_partial_3d(label: &str, msa_slice: &str, hbb_e7v: &str) {
    let tmp = tempfile::tempdir().expect("tempdir part3d");
    let models = write_nonuniform_tiny_pvvep_model(tmp.path());
    let sto = make_cluster_stockholm("HBB_PART", "PF99301.1", msa_slice, 24, &[20, 40]);
    let fasta_e7v = format!(">P68871\n{hbb_e7v}");
    let svc_part_3d = build_fixture_service(
        tmp.path(),
        &sto,
        vec![("7PART_D", Some("P68871"), &HBB_HUMAN_147[9..147])],
        Some(models),
    );
    let mut q = ConstructAuditQuery::new(&fasta_e7v);
    q.parent = Some(HBB_HUMAN_147);
    q.include_epistasis = true;
    let rep_part_e7v = svc_part_3d
        .audit_construct(&q)
        .expect("audit partial 3d e7v");
    assert!(
        rep_part_e7v.chains[0].surface_audit.is_some(),
        "[{label}] partial 10..=147 3D crystal 7PART_D must actually resolve as linked 3D template"
    );
    assert!(
        rep_part_e7v.chains[0].construct_fitness.is_none(),
        "[{label}] partial 10..=147 3D crystal missing pos 7 must NOT falsely score E7V as 0.0"
    );
    assert!(
        rep_part_e7v
            .skipped
            .iter()
            .any(|s| s.code == AuditSkippedCode::ParentMutationsOutsideScoredDomainSkipped),
        "[{label}] partial 3D crystal missing pos 7 must preserve PARENT_MUTATIONS_OUTSIDE_SCORED_DOMAIN"
    );
    assert!(
        check_report_coherence(&rep_part_e7v).is_empty(),
        "[{label}] partial-3D abstained report must pass coherence: {:?}",
        check_report_coherence(&rep_part_e7v)
    );

    // Mixed E7V + A70W (1-based pos 70 = index 69, modeled inside 10..=147):
    let hbb_mixed = mutate_ascii(HBB_HUMAN_147, &[(6, b'V'), (69, b'W')]);
    let fasta_mixed = format!(">P68871\n{hbb_mixed}");
    let mut q_mixed = ConstructAuditQuery::new(&fasta_mixed);
    q_mixed.parent = Some(HBB_HUMAN_147);
    q_mixed.include_epistasis = true;
    let rep_mixed = svc_part_3d
        .audit_construct(&q_mixed)
        .expect("audit mixed e7v + in-domain");
    let fit_mixed = rep_mixed.chains[0]
        .construct_fitness
        .as_ref()
        .expect("mixed E7V + in-domain mutation must score");
    assert!(
        matches!(
            fit_mixed.fitness_scope,
            Some(FitnessScope::DomainScoped {
                cargo_coverage_pct,
                ..
            }) if cargo_coverage_pct < 100.0
        ),
        "[{label}] mixed E7V + in-domain mutation must narrow to DomainScoped (< 100% cov), got {:?}",
        fit_mixed.fitness_scope
    );
    assert_eq!(fit_mixed.unscored_out_of_domain_positions, vec![cpos(7)]);
    assert!(
        usize::from(fit_mixed.mutated_positions) > fit_mixed.unscored_out_of_domain_positions.len(),
        "[{label}] mixed mutated_positions ({}) must strictly exceed unscored len",
        fit_mixed.mutated_positions
    );
    assert!(
        check_report_coherence(&rep_mixed).is_empty(),
        "[{label}] mixed report must pass Rule 23 + Rule 35: {:?}",
        check_report_coherence(&rep_mixed)
    );
}

#[test]
fn canary_mode1_unscored_hbb_e7v_delegates_to_3d_or_abstains_at_both_scope_regimes() {
    let hbb_e7v = mutate_ascii(HBB_HUMAN_147, &[(6, b'V')]); // 1-based pos 7: E -> V
    for (label, msa_slice) in [
        ("whole_cargo_eligible_92pct", &HBB_HUMAN_147[9..145]),
        ("domain_scoped_68pct", &HBB_HUMAN_147[47..147]),
    ] {
        verify_hbb_e7v_regime_full_and_absent_3d(label, msa_slice, &hbb_e7v);
        verify_hbb_e7v_regime_partial_3d(label, msa_slice, &hbb_e7v);
    }
}

#[test]
fn canary_in_domain_deletion_plus_flank_sub_and_rule35_coherence_bounds() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // MSA covers 10..=145 (`WholeCargo`-eligible partial span).
    let sto = make_cluster_stockholm("HBB_DEL", "PF99302.1", &HBB_HUMAN_147[9..145], 24, &[20]);
    let svc = build_fixture_service(tmp.path(), &sto, vec![], None);

    // Construct carries BOTH an out-of-domain flank sub (pos 7: E->V) AND a real 3-aa internal
    // deletion inside the scored span (indices 55..58).
    let mut del_plus_flank = mutate_ascii(HBB_HUMAN_147, &[(6, b'V')]);
    del_plus_flank.replace_range(55..58, "");
    let mut q = ConstructAuditQuery::new(&del_plus_flank);
    q.parent = Some(HBB_HUMAN_147);
    q.include_epistasis = true;
    let mut rep = svc.audit_construct(&q).expect("audit del + flank");
    let fit = rep.chains[0]
        .construct_fitness
        .as_ref()
        .expect("in-domain deletion + out-of-domain flank sub must remain scored");
    assert!(
        fit.delta_e_total < -1.0,
        "in-domain 3-aa deletion must retain strongly negative ΔE, got {}",
        fit.delta_e_total
    );
    assert_eq!(fit.unscored_out_of_domain_positions, vec![cpos(7)]);
    assert!(
        check_report_coherence(&rep).is_empty(),
        "in-domain deletion + flank sub must pass all coherence rules: {:?}",
        check_report_coherence(&rep)
    );

    // Positive Rule 35 check: neutral (delta_e_total == 0.0) in-domain mutation + 1 unscored flank
    // mutation where mutated_positions (2) > unscored.len() (1) must PASS Rule 35.
    let scored_span = ConstructSpan1::from_raw_1based(10, 144).expect("span");
    rep.chains[0].construct_fitness = Some(ConstructFitnessSummary {
        mutated_positions: 2,
        delta_e_indep: 0.0,
        delta_e_epistatic: 0.0,
        delta_e_epi_struct3d: None,
        delta_e_epi_evo: None,
        delta_e_total: 0.0,
        effect_class: Some(MutationalEffectClass::NearlyNeutral),
        reference_accession: Some("HBB_WT".to_owned()),
        reference_pct_id: 98.6,
        struct3d_delta_e: None,
        evo_delta_e: Some(0.0),
        fitness_source: Some(FitnessSource::AnalyticalMsaFallback),
        fitness_scope: Some(FitnessScope::DomainScoped {
            scored_span,
            cargo_coverage_pct: 92.5,
        }),
        unscored_out_of_domain_positions: vec![cpos(7)],
        top_stabilizing: Vec::new(),
        top_compensatory_pairs: Vec::new(),
    });
    assert!(
        check_report_coherence(&rep).is_empty(),
        "neutral in-domain + flank mutation report must satisfy invariants"
    );
}

// ============================================================================
// 2. Batch WT `mpnn_3d_delta_e` Anchoring + Rule 36 (`BatchWtMpnnNotZero`)
// ============================================================================

fn diverged_hbb_centroid() -> String {
    mutate_ascii(
        HBB_HUMAN_147,
        &[
            (10, b'A'),
            (22, b'K'),
            (35, b'D'),
            (48, b'E'),
            (61, b'Q'),
            (74, b'S'),
            (88, b'T'),
            (102, b'N'),
        ],
    )
}

#[test]
fn canary_batch_wt_struct3d_delta_e_anchored_to_zero_and_rule36() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let parent_str = HBB_HUMAN_147;
    let centroid_str = diverged_hbb_centroid();
    let sto = make_cluster_stockholm("HBB_VEP", "PF99303.1", &centroid_str, 24, &[30]);
    let model = write_nonuniform_tiny_pvvep_model(tmp.path());
    let svc = build_fixture_service(
        tmp.path(),
        &sto,
        vec![("7K4M_D", None, &centroid_str)],
        Some(model),
    );
    let mut_str = mutate_ascii(parent_str, &[(50, b'W')]);
    let batch_seqs = vec![format!(">WT\n{parent_str}"), format!(">MUT50W\n{mut_str}")];

    let mut q = ConstructAuditQuery::new(parent_str);
    q.parent = Some(parent_str);
    q.include_epistasis = true;
    q.batch_construct_seqs = Some(&batch_seqs);
    let rep = svc.audit_construct(&q).expect("audit batch vep");
    let lb = rep
        .batch_leaderboard
        .as_ref()
        .expect("batch_leaderboard present");
    let wt_entry = lb
        .iter()
        .find(|e| e.construct_label == "WT")
        .expect("WT entry");
    let mut_entry = lb
        .iter()
        .find(|e| e.construct_label == "MUT50W")
        .expect("MUT50W entry");
    assert_eq!(
        rep.batch_leaderboard_meta.as_ref().map(|m| m.ranking_mode),
        Some(BatchRankingMode::ParentAnchored)
    );
    assert_eq!(wt_entry.mutated_sites, 0);
    let wt_3d = wt_entry
        .struct3d_delta_e
        .expect("PvvepDual3dEvo batch must populate struct3d_delta_e");
    assert!(
        wt_3d.abs() <= 1e-5,
        "WT batch entry struct3d_delta_e must be anchored to 0.0 (|val| <= 1e-5), got {wt_3d}"
    );
    assert!(
        mut_entry.struct3d_delta_e.is_some_and(f32::is_finite),
        "Mutant batch entry must emit finite struct3d_delta_e, got {:?}",
        mut_entry.struct3d_delta_e
    );
    assert!(
        check_report_coherence(&rep).is_empty(),
        "Anchored batch PVVEP07 report must pass report invariants: {:?}",
        check_report_coherence(&rep)
    );
}

#[test]
fn canary_batch_wt_analytical_fallback_and_orphan_3d_anchoring() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let parent_str = HBB_HUMAN_147;
    let centroid_str = diverged_hbb_centroid();
    let wt_res = parse_res(parent_str);
    let mut_str = mutate_ascii(parent_str, &[(50, b'W')]);
    let batch_seqs = vec![format!(">WT\n{parent_str}"), format!(">MUT50W\n{mut_str}")];

    let centroid_res = parse_res(&centroid_str);
    let msa_rows: Vec<Vec<Residue>> = (0..16).map(|_| centroid_res.clone()).collect();
    let table = build_synthetic_hoisted_table(&centroid_res, &msa_rows, &[30]);
    let entries_direct = table
        .evaluate_construct_batch_with_options(
            &batch_seqs,
            BatchEvalOptions {
                parent_policy: BatchParentPolicy::ContextualParent(&wt_res),
                reference_envelope: None,
                indel_3d_context: None,
                parent_folded_core_cols: None,
                site_track: None,
                invalid_entry_indices: &[],
                expressed_parent_residues: None,
                ..BatchEvalOptions::default()
            },
        )
        .expect("direct batch");
    let wt_direct = entries_direct
        .entries
        .iter()
        .find(|e| e.construct_label == "WT")
        .unwrap();
    assert_eq!(wt_direct.mutated_sites, 0);
    assert!(
        wt_direct.composite_score.is_some_and(|v| v.abs() <= 1e-5),
        "Direct evaluator WT composite_score must be 0.0, got {:?}",
        wt_direct.composite_score
    );

    // Orphan 3D-only PVVEP07 batch anchoring check.
    let unrelated = "ACDEFGHIKLMNPQRSTVWY".repeat(6);
    let sto_orphan = make_cluster_stockholm("UNREL_ORPHAN", "PF99399.1", &unrelated, 8, &[]);
    let model = write_nonuniform_tiny_pvvep_model(tmp.path());
    let svc = build_fixture_service(
        tmp.path(),
        &sto_orphan,
        vec![("7K4M_D", Some("P68871"), parent_str)],
        Some(model),
    );
    let orphan_fasta = format!(">P68871\n{parent_str}");
    let mut q = ConstructAuditQuery::new(&orphan_fasta);
    q.parent = Some(parent_str);
    q.batch_construct_seqs = Some(&batch_seqs);
    let rep = svc.audit_construct(&q).expect("orphan pvvep batch");
    let orphan_wt = rep
        .batch_leaderboard
        .as_ref()
        .expect("orphan batch leaderboard")
        .iter()
        .find(|e| e.construct_label == "WT")
        .expect("orphan WT entry");
    assert_eq!(orphan_wt.mutated_sites, 0);
    assert!(
        orphan_wt.struct3d_delta_e.is_some_and(|v| v.abs() <= 1e-5),
        "Orphan Pvvep3dOnly WT struct3d_delta_e must be 0.0, got {:?}",
        orphan_wt.struct3d_delta_e
    );
}

// ============================================================================
// 3. `ParentAnchored` Batch Projection: TP53 P72R vs R175H & True Indels
// ============================================================================

fn diverged_tp53_centroid() -> String {
    let mut centroid_str = TP53_CORE_220.to_owned();
    centroid_str.replace_range(73..75, "");
    mutate_ascii(
        &centroid_str,
        &[
            (12, b'A'),
            (25, b'E'),
            (38, b'S'),
            (52, b'T'),
            (95, b'K'),
            (110, b'N'),
            (128, b'V'),
            (145, b'I'),
            (160, b'Q'),
            (195, b'D'),
        ],
    )
}

#[test]
fn canary_tp53_p72r_vs_r175h_end_to_end_and_auto_lockstep() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let centroid_str = diverged_tp53_centroid();
    assert_eq!(centroid_str.as_bytes()[172], b'R');
    let sto = make_cluster_stockholm("TP53_DIV", "PF99304.1", &centroid_str, 32, &[172]);
    let svc = build_fixture_service(tmp.path(), &sto, vec![], None);

    assert_eq!(TP53_CORE_220.as_bytes()[71], b'P');
    assert_eq!(TP53_CORE_220.as_bytes()[174], b'R');
    let p72r = mutate_ascii(TP53_CORE_220, &[(71, b'R')]);
    let r175h = mutate_ascii(TP53_CORE_220, &[(174, b'H')]);
    let panel = vec![
        format!(">WT\n{TP53_CORE_220}"),
        format!(">P72R\n{p72r}"),
        format!(">R175H\n{r175h}"),
    ];

    let mut q = ConstructAuditQuery::new(TP53_CORE_220);
    q.parent = Some(TP53_CORE_220);
    q.include_epistasis = true;
    q.batch_construct_seqs = Some(&panel);
    let rep = svc.audit_construct(&q).expect("audit tp53 panel");
    let lb = rep.batch_leaderboard.as_ref().expect("tp53 leaderboard");
    let wt_e = lb.iter().find(|e| e.construct_label == "WT").unwrap();
    let p72r_e = lb.iter().find(|e| e.construct_label == "P72R").unwrap();
    let r175h_e = lb.iter().find(|e| e.construct_label == "R175H").unwrap();
    assert_eq!(wt_e.mutated_sites, 0);
    assert_eq!(wt_e.primary_edit.as_deref(), None);
    assert_eq!(p72r_e.mutated_sites, 1);
    let p72r_edit = p72r_e.primary_edit.as_deref().unwrap_or("");
    assert!(!p72r_edit.starts_with("del") && p72r_edit.contains("P72R"));
    assert!(p72r_e.composite_score > r175h_e.composite_score);
    assert!(check_report_coherence(&rep).is_empty());

    let centroid_res = parse_res(&centroid_str);
    let mut msa_rows = vec![centroid_res.clone()];
    let alt_aa = *b"ADEKLQSTVN";
    for m in 0..24 {
        let mut r = centroid_res.clone();
        for (i, slot) in r.iter_mut().enumerate() {
            if i != 172 && (i + m * 3) % 7 == 0 {
                *slot = Residue::from_ascii(alt_aa[(i + m) % alt_aa.len()]).unwrap();
            }
        }
        msa_rows.push(r);
    }
    let table = build_synthetic_hoisted_table(&centroid_res, &msa_rows, &[172]);
    let parent_res = parse_res(TP53_CORE_220);

    let lb_forced = table
        .evaluate_construct_batch_with_options(
            &panel,
            BatchEvalOptions {
                parent_policy: BatchParentPolicy::ForcedVariantParent(&parent_res),
                ..BatchEvalOptions::default()
            },
        )
        .expect("forced batch");
    let p72r_f = lb_forced
        .entries
        .iter()
        .find(|e| e.construct_label == "P72R")
        .unwrap();
    let r175h_f = lb_forced
        .entries
        .iter()
        .find(|e| e.construct_label == "R175H")
        .unwrap();
    assert_eq!(p72r_f.mutated_sites, 1);
    assert!(p72r_f.composite_score > r175h_f.composite_score);

    let lb_auto = table
        .evaluate_construct_batch_with_options(&panel, BatchEvalOptions::default())
        .expect("auto 3-seq batch");
    let p72r_a = lb_auto
        .entries
        .iter()
        .find(|e| e.construct_label == "P72R")
        .unwrap();
    assert_eq!(lb_auto.meta.ranking_mode, BatchRankingMode::ParentAnchored);
    assert_eq!(p72r_a.mutated_sites, 1);

    let mut panel_leading_empty = vec![">EMPTY\n".to_owned()];
    panel_leading_empty.extend(panel.iter().cloned());
    let lb_auto_empty = table
        .evaluate_construct_batch_with_options(&panel_leading_empty, BatchEvalOptions::default())
        .expect("auto leading empty");
    let p72r_ae = lb_auto_empty
        .entries
        .iter()
        .find(|e| e.construct_label == "P72R")
        .unwrap();
    assert_eq!(
        lb_auto_empty.meta.ranking_mode,
        BatchRankingMode::ParentAnchored
    );
    assert_eq!(p72r_ae.mutated_sites, 1);
}

#[test]
fn canary_parent_anchored_true_indels_and_path1_floor_parity() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let centroid_str = diverged_tp53_centroid();
    let sto = make_cluster_stockholm("TP53_IND", "PF99304.2", &centroid_str, 32, &[172]);
    let svc = build_fixture_service(tmp.path(), &sto, vec![], None);

    let mut del1 = TP53_CORE_220.to_owned();
    del1.replace_range(120..121, "");
    let mut del3 = TP53_CORE_220.to_owned();
    del3.replace_range(120..123, "");
    let mut ins1 = TP53_CORE_220.to_owned();
    ins1.insert(120, 'G');
    let mut ins3 = TP53_CORE_220.to_owned();
    ins3.insert_str(120, "GSG");
    let mut comp_del_ins = TP53_CORE_220.to_owned();
    comp_del_ins.replace_range(115..116, "");
    comp_del_ins.insert(140, 'G');

    let indel_panel = vec![
        format!(">WT\n{TP53_CORE_220}"),
        format!(">DEL1\n{del1}"),
        format!(">DEL3\n{del3}"),
        format!(">INS1\n{ins1}"),
        format!(">INS3\n{ins3}"),
        format!(">COMP\n{comp_del_ins}"),
    ];
    let mut q_indel = ConstructAuditQuery::new(TP53_CORE_220);
    q_indel.parent = Some(TP53_CORE_220);
    q_indel.include_epistasis = true;
    q_indel.batch_construct_seqs = Some(&indel_panel);
    let rep_indel = svc.audit_construct(&q_indel).expect("audit indel panel");
    let lb_indel = rep_indel.batch_leaderboard.as_ref().expect("indel lb");
    let del1_e = lb_indel
        .iter()
        .find(|e| e.construct_label == "DEL1")
        .unwrap();
    let del3_e = lb_indel
        .iter()
        .find(|e| e.construct_label == "DEL3")
        .unwrap();
    let ins1_e = lb_indel
        .iter()
        .find(|e| e.construct_label == "INS1")
        .unwrap();
    let ins3_e = lb_indel
        .iter()
        .find(|e| e.construct_label == "INS3")
        .unwrap();
    let comp_e = lb_indel
        .iter()
        .find(|e| e.construct_label == "COMP")
        .unwrap();

    assert_eq!(del1_e.mutated_sites, 1);
    assert_eq!(del3_e.mutated_sites, 3);
    assert!(
        del1_e
            .primary_edit
            .as_deref()
            .unwrap_or("")
            .contains("del121 (-1aa")
    );
    assert!(
        del3_e
            .primary_edit
            .as_deref()
            .unwrap_or("")
            .contains("del121-123 (-3aa")
    );
    assert!(
        ins1_e
            .primary_edit
            .as_deref()
            .unwrap_or("")
            .contains("INS 120+1")
    );
    assert!(
        ins3_e
            .primary_edit
            .as_deref()
            .unwrap_or("")
            .contains("INS 120+3")
    );
    assert!(del3_e.composite_score < del1_e.composite_score);
    assert!(ins3_e.composite_score < ins1_e.composite_score);
    assert!(
        comp_e
            .primary_edit
            .as_deref()
            .unwrap_or("")
            .starts_with("del")
            || comp_e
                .primary_edit
                .as_deref()
                .unwrap_or("")
                .starts_with("INS")
    );
    assert!(check_report_coherence(&rep_indel).is_empty());
}

#[test]
fn canary_parent_mediated_path1_floor_parity() {
    let short_parent = parse_res("MKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQSGQRWELALGR");
    let mut short_orth = short_parent.clone();
    for (idx, alt) in [
        (3, Residue::I),
        (9, Residue::I),
        (19, Residue::I),
        (23, Residue::I),
        (24, Residue::D),
        (29, Residue::D),
    ] {
        short_orth[idx] = alt;
    }
    let parent_map =
        ParentCentroidProjection::build(&short_parent, &short_parent).expect("short map");
    let mut aligner = AlignerScratch::new();
    let mut cp_buf = Vec::new();
    let mut out_pairs = Vec::new();
    assert_eq!(
        project_candidate_via_parent_to_centroid_pairs_into(
            ParentMediatedProjectionRequest {
                cand_slice: &short_orth,
                parent: &parent_map,
                mode: ParentMediatedProjectionMode::ContextualOrAuto,
                min_aligned_cols: 12,
            },
            &mut aligner,
            &mut cp_buf,
            &mut out_pairs,
        ),
        ParentMediatedProjectionOutcome::FallbackToDirectCentroid
    );
    assert_ne!(
        project_candidate_via_parent_to_centroid_pairs_into(
            ParentMediatedProjectionRequest {
                cand_slice: &short_orth,
                parent: &parent_map,
                mode: ParentMediatedProjectionMode::StrictParentAnchored,
                min_aligned_cols: 12,
            },
            &mut aligner,
            &mut cp_buf,
            &mut out_pairs,
        ),
        ParentMediatedProjectionOutcome::FallbackToDirectCentroid
    );
}

// ============================================================================
// 4. DMS Locked-Window Diagnostic (`S3_07`: `AuditSkippedCode::DmsSkipped`)
// ============================================================================

#[test]
fn canary_dms_all_locked_window_emits_dms_skipped_and_passes_coherence() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // Lock columns 30..36 (0-based -> 1-based 31..=36) at 100% conservation across all 32 members.
    let locked_cols: Vec<usize> = (30..36).collect();
    let sto = make_cluster_stockholm("LOCK_FAM", "PF99305.1", HBB_HUMAN_147, 32, &locked_cols);
    let svc = build_fixture_service(tmp.path(), &sto, vec![], None);

    let mut q = ConstructAuditQuery::new(HBB_HUMAN_147);
    q.include_epistasis = true;
    q.dms_span = ConstructSpan1::from_raw_1based(31, 36);
    let rep = svc.audit_construct(&q).expect("audit locked dms window");
    let dms = rep.dms_window.as_ref().expect("dms_window present");
    assert_eq!(dms.window_cols, 6);
    assert_eq!(dms.mutable_columns_count, 0);
    assert_eq!(dms.locked_columns_count, 6);
    assert!(
        dms.top_single_mutants.is_empty(),
        "All-locked DMS window must score 0 single mutants"
    );
    assert!(
        rep.skipped.iter().any(|s| {
            s.code == AuditSkippedCode::DmsSkipped && s.reason.contains("locked/ultraconserved")
        }),
        "All-locked DMS window must emit explanatory AuditSkippedCode::DmsSkipped in checks.skipped: {:?}",
        rep.skipped
    );
    assert!(
        check_report_coherence(&rep).is_empty(),
        "All-locked DMS window report must pass coherence (incl. COH-DMS-LOCK-4): {:?}",
        check_report_coherence(&rep)
    );
}

// ============================================================================
// 5. AUDIT-KI-08: Unmodeled IDR (`P72R`) vs. Folded DBD Hotspots (`R273H`, `R248Q`, `C176F`, `R175H`)
// ============================================================================

/// 295-aa human `TP53` segment (`1..=295`) spanning the unmodeled N-terminal IDR (`1..=93`, `P72`
/// at 1-based pos 72) and the full folded DNA-binding domain (`94..=292`, containing cancer
/// hotspots `R175`, `C176`, `R248`, `R273`).
const TP53_NIDR_AND_DBD_295: &str = concat!(
    "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGPDEAPRMPEAAPPVAPAPAAP",
    "TPAAPAPAPSWPLSSSVPSQKTYQGSYGFRLGFLHSGTAKSVTCTYSPALNKMFCQLAKTCPVQLWVDSTPPPGTRVRAM",
    "AIYKQSQHMTEVVRRCPHHERCSDSDGLAPPQHLIRVEGNLRVEYLDDRNTFRHSVVVPYEPPEVGSDCTTIHYNYMCNS",
    "SCMGGMNRRPILTIITLEDSSGNLLGRNSFEVRVCACPGRDRRTEEENLRKKGEP"
);

fn build_ki08_p53_stockholm(wt: &str) -> String {
    let locked = [174usize, 175, 247, 272];
    let alt_aa = *b"ADEKLQSTVN";
    let mut sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID   TP53_KI08\n#=GF AC   PF99308.1\nP04637/1-{} {wt}\n",
        wt.len()
    );
    for m in 0..36usize {
        let mut bytes = wt.as_bytes().to_vec();
        for (pos, slot) in bytes.iter_mut().enumerate() {
            if locked.contains(&pos) {
                continue;
            }
            if pos == 140 || pos == 144 {
                if m % 2 == 0 {
                    *slot = if pos == 140 { b'K' } else { b'E' };
                }
                continue;
            }
            let h = pos
                .wrapping_mul(131)
                .wrapping_add(m.wrapping_mul(37))
                .wrapping_add((pos ^ m).wrapping_mul(17));
            if pos == 71 {
                // Polymorphic vertebrate N-IDR site (P/A/S/T/Q, without R in close clade) so P72R
                // has a non-trivial negative MSA delta while staying far less conserved than DBD.
                if m % 3 != 0 {
                    *slot = b"ASTQP"[m % 5];
                }
            } else if h % 3 == 0 {
                let cand = alt_aa[h % alt_aa.len()];
                if cand != *slot {
                    *slot = cand;
                }
            }
        }
        let seq = String::from_utf8(bytes).expect("utf8");
        let _ = writeln!(sto, "TP53_M{m:02}/1-{} {seq}", seq.len());
    }
    sto.push_str("//\n");
    sto
}

#[test]
fn canary_ki08_p53_unmodeled_idr_p72r_ranks_above_folded_dbd_hotspots_and_zero_epi() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let models = write_nonuniform_tiny_pvvep_model(tmp.path());
    // Build a 36-member MSA over TP53 (1..=295) activating GemmeTraceAndMinDist, with locked
    // conserved DBD hotspots R175 (174), C176 (175), R248 (247), R273 (272) and a genuine 3D
    // co-evolving pair inside the folded DBD (cols 140 & 144, <= 12 A apart).
    let wt = TP53_NIDR_AND_DBD_295;
    assert_eq!(wt.as_bytes()[71], b'P');
    assert_eq!(wt.as_bytes()[174], b'R');
    assert_eq!(wt.as_bytes()[175], b'C');
    assert_eq!(wt.as_bytes()[247], b'R');
    assert_eq!(wt.as_bytes()[272], b'R');
    let sto = build_ki08_p53_stockholm(wt);

    // Partial experimental `.p3d` template covering folded DBD `94..=292` (199/295 = 67% >= 50%),
    // leaving N-terminal IDR `1..=93` (including `P72`) completely unmodeled.
    let dbd_slice = &wt[93..292];
    let svc = build_fixture_service(
        tmp.path(),
        &sto,
        vec![("6XRE_M", Some("P04637"), dbd_slice)],
        Some(models),
    );

    let batch_seqs = vec![
        format!(">WT\n{wt}"),
        format!(">P72R\n{}", mutate_ascii(wt, &[(71, b'R')])),
        format!(">R175H\n{}", mutate_ascii(wt, &[(174, b'H')])),
        format!(">C176F\n{}", mutate_ascii(wt, &[(175, b'F')])),
        format!(">R248Q\n{}", mutate_ascii(wt, &[(247, b'Q')])),
        format!(">R273H\n{}", mutate_ascii(wt, &[(272, b'H')])),
    ];
    let fasta_wt = format!(">P04637\n{wt}");
    let mut q = ConstructAuditQuery::new(&fasta_wt);
    q.parent = Some(wt);
    q.include_epistasis = true;
    q.batch_construct_seqs = Some(&batch_seqs);
    let rep = svc.audit_construct(&q).expect("audit ki08 p53 batch");

    assert_eq!(
        rep.chains[0].epistasis_gating_mode,
        Some(pvault_core::epistasis::EpistasisGatingMode::Contact3dGated),
        "Partial DBD 3D template must activate Contact3dGated"
    );
    let meta = rep
        .batch_leaderboard_meta
        .as_ref()
        .expect("batch_leaderboard_meta present");
    assert_eq!(meta.fitness_source, FitnessSource::PvvepDual3dEvo);
    let lb = rep
        .batch_leaderboard
        .as_ref()
        .expect("batch_leaderboard present");
    let find_entry = |lbl: &str| {
        lb.iter()
            .find(|e| e.construct_label == lbl)
            .unwrap_or_else(|| panic!("missing batch entry {lbl}"))
    };
    let e_wt = find_entry("WT");
    let e_p72r = find_entry("P72R");
    let e_r175h = find_entry("R175H");
    let e_c176f = find_entry("C176F");
    let e_r248q = find_entry("R248Q");
    let e_r273h = find_entry("R273H");

    assert!(e_wt.composite_score.is_some_and(|v| v.abs() <= 1e-5));
    assert!(e_wt.struct3d_delta_e.is_some_and(|v| v.abs() <= 1e-5));
    assert_eq!(
        e_p72r.struct3d_delta_e, None,
        "Unmodeled N-IDR P72R must have no struct3d delta"
    );
    assert_eq!(
        e_p72r.delta_e_epistatic,
        Some(0.0),
        "Unmodeled N-IDR P72R must incur 0.0 phantom delta_e_epistatic under Contact3dGated, got {:?}",
        e_p72r.delta_e_epistatic
    );
    let p72r_score = e_p72r.composite_score.expect("P72R score");
    for hotspot in [e_r273h, e_r248q, e_c176f, e_r175h] {
        let hs_score = hotspot.composite_score.expect("hotspot score");
        assert!(
            p72r_score > hs_score,
            "Unmodeled IDR P72R ({p72r_score:.3}) must rank strictly above folded DBD hotspot {} ({hs_score:.3})",
            hotspot.construct_label
        );
    }
    assert!(
        check_report_coherence(&rep).is_empty(),
        "KI-08 p53 batch report must satisfy all coherence rules: {:?}",
        check_report_coherence(&rep)
    );
}

#[test]
fn test_rm172_vep_disabled_by_flag_emits_skipped_code_on_3d_eval() {
    let dir = tempfile::tempdir().expect("tempdir");
    let sto = make_cluster_stockholm("PF99172", "P04637", TP53_CORE_220, 28, &[]);

    // 1. DisabledByFlag on service + epistasis requested -> emits VepDisabledByFlagSkipped.
    let svc_disabled = build_fixture_service(
        dir.path(),
        &sto,
        vec![("P04637", Some("1TUP_A"), TP53_CORE_220)],
        None,
    )
    .with_vep_disabled_by_flag();
    let mut q = ConstructAuditQuery::new(TP53_CORE_220).with_vault_name("rm172");
    q.include_epistasis = true;
    let rep_disabled = svc_disabled.audit_construct(&q).expect("audit disabled");
    assert!(
        rep_disabled
            .skipped
            .iter()
            .any(|s| s.code == AuditSkippedCode::VepDisabledByFlagSkipped),
        "Expected VepDisabledByFlagSkipped in skipped, got: {:?}",
        rep_disabled.skipped
    );
    assert!(
        check_report_coherence(&rep_disabled).is_empty(),
        "DisabledByFlag audit report must pass all coherence rules: {:?}",
        check_report_coherence(&rep_disabled)
    );

    // 2. When PVVEP07 model is loaded, VepDisabledByFlagSkipped must NOT be emitted.
    let models = write_nonuniform_tiny_pvvep_model(dir.path());
    let svc_loaded = build_fixture_service(
        dir.path(),
        &sto,
        vec![("P04637", Some("1TUP_A"), TP53_CORE_220)],
        Some(models),
    );
    let rep_loaded = svc_loaded.audit_construct(&q).expect("audit loaded");
    assert!(
        !rep_loaded
            .skipped
            .iter()
            .any(|s| s.code == AuditSkippedCode::VepDisabledByFlagSkipped),
        "Loaded PVVEP07 model must NOT emit VepDisabledByFlagSkipped"
    );
    assert!(check_report_coherence(&rep_loaded).is_empty());
}

fn write_tiny_pvvep08_model(dir: &Path) -> Arc<MappedPvvepModel> {
    use pvault_core::biophysics::pvvep::{
        Pvvep08FusionMode, Pvvep08IndelPhysMode, SyntheticPvvep08Spec, build_synthetic_pvvep08_buf,
    };

    let models_dir = dir.join("models_v8");
    std::fs::create_dir_all(&models_dir).expect("mkdir models_v8");
    let buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
        num_members_3d: 1,
        num_members_evo: 1,
        s3d_hidden_dim: 16,
        evo_hidden_dim: 16,
        s3d_num_layers: 1,
        evo_num_layers: 1,
        s3d_k_neighbors: 4,
        evo_k_neighbors: 4,
        partner_k_neighbors: 2,
        evo_use_gauss_dca_skip: false,
        fusion_mode: Pvvep08FusionMode::AdditiveBayesianPoeV82,
        indel_phys_mode: Pvvep08IndelPhysMode::C2FixInsBbvolAnmclos,
        fusion_indel_phys3d_alpha: 1.0,
        seed: 0x0082_E2E0,
        ..SyntheticPvvep08Spec::default()
    });
    let path = models_dir.join("pvvep08_v82_poe_c2_synth.pvvep");
    std::fs::write(&path, buf.as_bytes()).expect("write synthetic pvvep08");
    Arc::new(MappedPvvepModel::open(&path).expect("open synthetic pvvep08"))
}

#[test]
fn test_rm191_pvvep08_audit_svc_end_to_end_single_indel_batch_and_dms() {
    let dir = tempfile::tempdir().expect("tempdir");
    let wt = HBB_HUMAN_147;
    let sto = make_cluster_stockholm("HBB_V8", "P68871", wt, 28, &[]);
    let v8_model = write_tiny_pvvep08_model(dir.path());
    let svc = build_fixture_service(
        dir.path(),
        &sto,
        vec![("1A3N_B", Some("P68871"), wt)],
        Some(v8_model),
    );

    // 1. Single-construct point mutant scored via PVVEP08 Dual (zero silent analytical fallback).
    let sub_seq = mutate_ascii(wt, &[(20, b'W')]);
    let mut q_sub = ConstructAuditQuery::new(&sub_seq);
    q_sub.parent = Some(wt);
    q_sub.include_epistasis = true;
    let rep_sub = svc.audit_construct(&q_sub).expect("audit pvvep08 sub");
    let fit_sub = rep_sub.chains[0]
        .construct_fitness
        .as_ref()
        .expect("construct_fitness present for point mutant");
    assert_eq!(fit_sub.fitness_source, Some(FitnessSource::PvvepDual3dEvo));
    assert!(fit_sub.delta_e_total.is_finite());
    assert!(fit_sub.struct3d_delta_e.is_some_and(f32::is_finite));
    assert!(
        check_report_coherence(&rep_sub).is_empty(),
        "PVVEP08 single-sub report coherence: {:?}",
        check_report_coherence(&rep_sub)
    );

    // 2. Single-construct in-frame deletion scored via PVVEP08 UnifiedMdi + C2 3D indel physics.
    let del_seq = format!("{}{}", &wt[..40], &wt[42..]);
    let mut q_del = ConstructAuditQuery::new(&del_seq);
    q_del.parent = Some(wt);
    q_del.include_epistasis = true;
    let rep_del = svc.audit_construct(&q_del).expect("audit pvvep08 indel");
    let fit_del = rep_del.chains[0]
        .construct_fitness
        .as_ref()
        .expect("construct_fitness present for deletion");
    assert_eq!(fit_del.fitness_source, Some(FitnessSource::PvvepDual3dEvo));
    assert!(fit_del.delta_e_total.is_finite());
    assert!(
        check_report_coherence(&rep_del).is_empty(),
        "PVVEP08 single-indel report coherence: {:?}",
        check_report_coherence(&rep_del)
    );

    // 3. Batch leaderboard (WT + point sub + double mutant + deletion + insertion) + windowed DMS.
    let dbl_seq = mutate_ascii(wt, &[(20, b'W'), (25, b'A')]);
    let ins_seq = format!("{}AG{}", &wt[..50], &wt[50..]);
    let batch_seqs = vec![
        format!(">WT\n{wt}"),
        format!(">SUB\n{sub_seq}"),
        format!(">DBL\n{dbl_seq}"),
        format!(">DEL\n{del_seq}"),
        format!(">INS\n{ins_seq}"),
    ];
    let mut q_batch = ConstructAuditQuery::new(wt);
    q_batch.parent = Some(wt);
    q_batch.include_epistasis = true;
    q_batch.batch_construct_seqs = Some(&batch_seqs);
    q_batch.dms_span = ConstructSpan1::from_raw_1based(15, 22);
    let rep_batch = svc
        .audit_construct(&q_batch)
        .expect("audit pvvep08 batch + dms");
    let meta = rep_batch
        .batch_leaderboard_meta
        .as_ref()
        .expect("batch_leaderboard_meta");
    assert_eq!(meta.vep_model.as_deref(), Some("PVVEP08"));
    assert_eq!(meta.fitness_source, FitnessSource::PvvepDual3dEvo);

    let lb = rep_batch
        .batch_leaderboard
        .as_ref()
        .expect("batch_leaderboard");
    assert_eq!(lb.len(), 5);
    for entry in lb {
        assert!(
            entry.composite_score.is_some_and(f32::is_finite),
            "PVVEP08 batch entry '{}' must have finite composite_score: {entry:?}",
            entry.construct_label
        );
    }

    let dms = rep_batch.dms_window.as_ref().expect("dms_window present");
    assert_eq!(dms.fitness_source, Some(FitnessSource::PvvepDual3dEvo));
    assert!(dms.evaluated_single_mutants > 0);
    assert_eq!(
        dms.all_single_mutants.len(),
        usize::try_from(dms.evaluated_single_mutants).expect("u32 fits usize")
    );
    assert!(
        dms.all_single_mutants
            .iter()
            .all(|m| m.composite_score.is_finite() && m.struct3d_delta_e.is_some())
    );
    assert!(
        check_report_coherence(&rep_batch).is_empty(),
        "PVVEP08 batch+DMS report coherence: {:?}",
        check_report_coherence(&rep_batch)
    );
}
