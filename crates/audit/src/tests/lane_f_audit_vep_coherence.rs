//! Lane F regression tests covering Conjecture #280 audit + VEP coherence invariants:
//! - `INV-F1-SEVERED-PFAM-LABEL-2` (50%..79% vs <50% Pfam label & novelty decoupling)
//! - `INV-F2-EXPLICIT-CLUSTER-PIN-1` (strict single-cluster isolation vs unpinned pooling)
//! - `INV-F2-OPTIMIZE-AUDIT-POOLER-PARITY-2` (`evaluate_construct` vs `optimize_construct` parity)
//! - `INV-F2-CONTACT3D-PROVENANCE-3` (`AuditDetailLevel::Summary` lockstep clearing)
//! - `INV-F4-COFACTOR-SKIPPED-HONESTY-1` (honest `COFACTOR_CHECK_SKIPPED` wording)

use super::fixtures::make_minimal_chain_dto;
use crate::diagnostics::multimer::ChainCofactorAuditState;
use crate::vep_landscape::{VepDriverContext, VepTargetInput};
use crate::vep_optimize::{
    DevelopabilityCheckMode, OptimizeStrategyKind, PvvepOptimizeRequest, PvvepOptimizeService,
};
use crate::{
    AuditDetailLevel, AuditSkippedCode, ConstructAuditQuery, EpistasisContactSource, MsaSourceKind,
    TruncatedPfamLabel, VaultAuditExt, project_report_for_detail,
};
use pvault_core::biophysics::pvvep::{SyntheticPvvep08Spec, build_synthetic_pvvep08_buf};
use pvault_core::epistasis::EpistasisGatingMode;
use pvault_core::types::{ClusterId, Residue, TopologyMode};
use pvault_query::reader::ClusterSelector;
use pvault_query::service::{MappedPvvepModel, VaultService};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::reader::VaultReader;
use pvault_storage::writer::VaultWriter;
use std::fmt::Write as _;
use std::sync::Arc;

/// Builds a two-cluster homologous `.pvault` (Cluster 0: `Ser13` PurZ-like; Cluster 1: `Asp13`
/// PurA-like homologous sibling) plus a synthetic dual-tower `PVVEP08` model.
fn build_two_homologous_clusters_with_vep(
    dir: &std::path::Path,
) -> (VaultService<LocalMmapStorage>, String, ClusterId) {
    // 60 aa non-periodic sequence; Cluster 0 has S at pos 13 with 12 mutually <75% identical
    // members (giving Ekeberg Neff >= 8.0 > 5.0 shallow-clade floor so Stage-2 PVVEP08 EvoTower
    // executes), while Cluster 1 has 12 homologous members (~62% id to Cluster 0, D at pos 13)
    // that unpinned multi-cluster pooling merges in.
    let base_c0 = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let alt_aa = b"DEFGHIKLMNPQRSTVWYAC";
    let mut sto = String::from(
        "# STOCKHOLM 1.0\n\
         #=GF ID PurZ_Fam\n\
         #=GF AC PF00709.1\n",
    );
    let _ = writeln!(sto, "PURZ_WT/1-60 {base_c0}");
    for i in 1..12usize {
        let mut bytes = base_c0.as_bytes().to_vec();
        // Mutate 14 distinct non-pos-13 positions per member so pairwise identity < 78% (high Neff)
        for k in 0..14usize {
            let pos = (i * 5 + k * 3) % 60;
            if pos != 12 && pos != 0 {
                bytes[pos] = alt_aa[(pos + i * 3 + k) % 20];
            }
        }
        let s = String::from_utf8(bytes).expect("ascii");
        let _ = writeln!(sto, "PURZ_M{i}/1-60 {s}");
    }
    sto.push_str("//\n# STOCKHOLM 1.0\n#=GF ID PurA_Fam\n#=GF AC PF00709.2\n");
    // Cluster 1 centroid (~70% id to base_c0, D at pos 13) + 12 diverse members
    let mut c1_base = base_c0.as_bytes().to_vec();
    c1_base[12] = b'D';
    for p in [4usize, 9, 17, 23, 29, 35, 41, 47, 53, 57] {
        c1_base[p] = alt_aa[(p + 7) % 20];
    }
    let c1_base_str = String::from_utf8(c1_base.clone()).expect("ascii");
    let _ = writeln!(sto, "PURA_WT/1-60 {c1_base_str}");
    for i in 1..12usize {
        let mut bytes = c1_base.clone();
        for k in 0..14usize {
            let pos = (i * 7 + k * 4) % 60;
            if pos != 12 && pos != 0 {
                bytes[pos] = alt_aa[(pos + i * 5 + k) % 20];
            }
        }
        let s = String::from_utf8(bytes).expect("ascii");
        let _ = writeln!(sto, "PURA_M{i}/1-60 {s}");
    }
    sto.push_str("//\n");

    let vault_path = dir.join("purz_pura.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    pvault_test_utils::parse_stockholm_stream(std::io::Cursor::new(sto.as_bytes()), |c| {
        writer.add_cluster(c)
    })
    .expect("parse stockholm");
    writer.finish(&vault_path).expect("finish vault");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open")).expect("reader"),
    );

    let model_buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
        s3d_hidden_dim: 16,
        evo_hidden_dim: 16,
        s3d_num_layers: 1,
        evo_num_layers: 1,
        evo_hopfield_rank: 2,
        ..SyntheticPvvep08Spec::default()
    });
    let model_path = dir.join("lane_f.pvvep");
    std::fs::write(&model_path, model_buf.as_bytes()).expect("write model");
    let vep = Arc::new(MappedPvvepModel::open(&model_path).expect("open vep"));

    let cid0 = ClusterId::new(0).expect("cid 0");
    let svc = VaultService::new(reader).with_vep_model(vep);
    (svc, base_c0.to_owned(), cid0)
}

#[test]
fn inv_f2_explicit_cluster_pin_isolates_cluster_and_unifies_optimize_pooler() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (svc, wt_seq, cid0) = build_two_homologous_clusters_with_vep(dir.path());

    // 1. Cluster-scoped bitmap helper strictly includes Cluster 0 and excludes Cluster 1.
    let bm0 = crate::chain_eval::pvvep::PvvepMsaStageCtx::<LocalMmapStorage>::build_pinned_cluster_bitmap(
        svc.reader(),
        cid0,
        None,
    )
    .expect("cluster 0 bitmap");
    let c0_meta = svc
        .reader()
        .index_view()
        .cluster_meta(cid0)
        .expect("c0 meta");
    let c1_meta = svc
        .reader()
        .index_view()
        .cluster_meta(ClusterId::new(1).expect("cid 1"))
        .expect("c1 meta");
    assert!(bm0.contains(c0_meta.first_seq_id));
    assert!(
        !bm0.contains(c1_meta.first_seq_id),
        "pinned cluster bitmap MUST exclude Cluster 1 SeqIds"
    );

    // 2. Explicit `cluster=0` pin on a single-mutant query against parent `wt_seq`:
    //    MUST report `msa_source = PinnedCluster`, `neff == cluster_neff`, and strictly stay
    //    within Cluster 0 (zero cross-cluster expansion into Cluster 1).
    let mut query_mut = wt_seq.as_bytes().to_vec();
    query_mut[0] = b'V';
    let query_mut_str = String::from_utf8(query_mut).expect("ascii");

    let mut pinned_q = ConstructAuditQuery::new(&query_mut_str);
    pinned_q.cluster_selector = Some(ClusterSelector::ById(cid0));
    pinned_q.parent = Some(&wt_seq);
    pinned_q.include_epistasis = true;
    let pinned_rep = svc.audit_construct(&pinned_q).expect("pinned audit");
    let pinned_ch = &pinned_rep.chains[0];
    assert_eq!(pinned_ch.msa_source, Some(MsaSourceKind::PinnedCluster));
    let pinned_c_neff = pinned_ch.cluster_neff.expect("pinned cluster_neff");
    let pinned_neff = pinned_ch.neff.expect("pinned neff");
    assert!(
        (pinned_neff - (pinned_c_neff * 10.0).round() / 10.0).abs() < 1e-3,
        "pinned neff ({pinned_neff}) must equal 1-dp rounded cluster_neff ({pinned_c_neff})"
    );
    let pinned_msa_neff = pinned_ch.msa_neff.expect("pinned msa_neff when Evo ran");

    // 3. Unpinned query on the SAME construct preserves multi-cluster pooling (merges Cluster 0 + 1).
    let mut unpinned_q = ConstructAuditQuery::new(&query_mut_str);
    unpinned_q.parent = Some(&wt_seq);
    unpinned_q.include_epistasis = true;
    let unpinned_rep = svc.audit_construct(&unpinned_q).expect("unpinned audit");
    let unpinned_ch = &unpinned_rep.chains[0];
    assert_eq!(
        unpinned_ch.msa_source,
        Some(MsaSourceKind::PooledMultiCluster),
        "unpinned homologous cluster pair must retain PooledMultiCluster"
    );
    let unpinned_msa_neff = unpinned_ch.msa_neff.expect("unpinned msa_neff");
    assert!(
        unpinned_msa_neff > pinned_msa_neff + 0.5,
        "unpinned pooled msa_neff ({unpinned_msa_neff}) must strictly exceed pinned single-cluster msa_neff ({pinned_msa_neff})"
    );

    // 4. Unified MSA pooler parity: `optimize_construct` on `wt_seq` matches unpinned
    //    `evaluate_construct` on `msa_source`, `cluster_neff`, and `msa_neff`.
    let ctx = VepDriverContext::from_service(&svc).expect("vep ctx");
    let mut opt_req = PvvepOptimizeRequest::with_defaults(VepTargetInput::SequenceOrFasta(&wt_seq));
    opt_req.min_mutations = 1;
    opt_req.max_mutations = 1;
    opt_req.top_k = 2;
    opt_req.strategy = OptimizeStrategyKind::Beam;
    opt_req.developability_mode = DevelopabilityCheckMode::Skipped;
    let opt_rep = PvvepOptimizeService::optimize(&ctx, &opt_req).expect("optimize");
    assert_eq!(opt_rep.msa_source, MsaSourceKind::PooledMultiCluster);
    assert!(opt_rep.msa_neff.is_some());
    let opt_msa_neff = opt_rep.msa_neff.expect("opt msa_neff");
    assert!(
        (opt_msa_neff - unpinned_msa_neff).abs() < 1e-2,
        "optimize_construct msa_neff ({opt_msa_neff}) must match evaluate_construct ({unpinned_msa_neff})"
    );
    let opt_c_neff = opt_rep.cluster_neff.expect("opt cluster_neff");
    assert!(
        (opt_c_neff - pinned_c_neff).abs() < 1e-2,
        "optimize_construct cluster_neff ({opt_c_neff}) must match single-cluster neff ({pinned_c_neff})"
    );
}

#[test]
fn inv_f1_truncated_pfam_label_and_novelty_decoupling() {
    let below = TruncatedPfamLabel::SevereBelowHalf("PF00709".to_owned());
    assert_eq!(below.display_label(), "PF00709");
    assert_eq!(below.below_half_label(), Some("PF00709"));

    let above = TruncatedPfamLabel::SevereAboveHalf("PF00709".to_owned());
    assert_eq!(above.display_label(), "PF00709");
    assert_eq!(
        above.below_half_label(),
        None,
        "50%..79% truncation must display real Pfam accession without triggering false <50% novelty suppression"
    );
}

#[test]
fn inv_f4_cofactor_skipped_honest_wording() {
    let reason = ChainCofactorAuditState::PredictedOrNo3d
        .skipped_reason()
        .expect("PredictedOrNo3d emits skipped reason");
    assert!(
        reason.contains("experimental holo-3D ligand")
            && reason.contains("prosthetic metal/redox motif")
            && reason.contains("Walker-A"),
        "COFACTOR_CHECK_SKIPPED wording must honestly describe holo-3D / prosthetic scope and transient NTP/Mg2+ caveats; got: {reason}"
    );
    assert!(
        !reason.contains("no sequence/Pfam cofactor motif detected"),
        "stale misleading phrasing must not appear: {reason}"
    );
    let exp_non_apo = ChainCofactorAuditState::ExperimentalNonApoOrLowRes
        .skipped_reason()
        .expect("ExperimentalNonApoOrLowRes emits skipped reason");
    assert!(
        exp_non_apo.contains("Experimental PDB template")
            && !exp_non_apo.contains("AFDB/predicted"),
        "ExperimentalNonApoOrLowRes must never falsely claim AFDB/predicted: {exp_non_apo}"
    );
    assert_eq!(
        AuditSkippedCode::CofactorCheckSkipped.as_str(),
        "COFACTOR_CHECK_SKIPPED"
    );
}

#[test]
fn inv_f2_detail_summary_clears_epistasis_contact_provenance_in_lockstep() {
    let mut ch = make_minimal_chain_dto(&[Residue::A; 40]);
    ch.epistasis_gating_mode = Some(EpistasisGatingMode::Contact3dGated);
    ch.epistasis_contact_source = Some(EpistasisContactSource::ClusterCentroid3d);
    ch.epistasis_contact_template = Some("AF-P0A6F5-F1".to_owned());

    let mut report = crate::ConstructAuditReportDto {
        chains: vec![ch],
        ..crate::ConstructAuditReportDto::default()
    };
    project_report_for_detail(&mut report, AuditDetailLevel::Summary, false);
    assert_eq!(report.chains[0].epistasis_gating_mode, None);
    assert_eq!(report.chains[0].epistasis_contact_source, None);
    assert_eq!(report.chains[0].epistasis_contact_template, None);
}

#[test]
fn inv_f2_provenance_enum_serde_matches_as_str_exactly() {
    for src in [
        MsaSourceKind::PinnedCluster,
        MsaSourceKind::SingleCluster,
        MsaSourceKind::PooledMultiCluster,
        MsaSourceKind::None,
    ] {
        assert_eq!(
            serde_json::to_value(src).expect("serialize MsaSourceKind"),
            serde_json::json!(src.as_str())
        );
    }
    for contact_src in [
        EpistasisContactSource::ConstructTemplate3d,
        EpistasisContactSource::ClusterCentroid3d,
    ] {
        assert_eq!(
            serde_json::to_value(contact_src).expect("serialize EpistasisContactSource"),
            serde_json::json!(contact_src.as_str())
        );
    }
    assert_eq!(
        serde_json::to_value(EpistasisContactSource::ConstructTemplate3d).expect("ser"),
        serde_json::json!("construct_template_3d")
    );
    assert_eq!(
        serde_json::to_value(EpistasisContactSource::ClusterCentroid3d).expect("ser"),
        serde_json::json!("cluster_centroid_3d")
    );
}

#[test]
fn inv_f2_unpinned_batch_auto_seeded_cluster_pin_preserves_pooling_and_stage4_parity() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (svc, wt_seq, _cid0) = build_two_homologous_clusters_with_vep(dir.path());
    let mut mut1 = wt_seq.as_bytes().to_vec();
    mut1[0] = b'V';
    let mut2 = {
        let mut b = wt_seq.as_bytes().to_vec();
        b[1] = b'A';
        String::from_utf8(b).expect("ascii")
    };
    let batch = [String::from_utf8(mut1).expect("ascii"), mut2];

    // Unpinned batch with empty `fasta_or_seq` triggers `ClusterPin::AutoSeededForSuite` —
    // MUST preserve unpinned multi-cluster pooling (NOT `PinnedCluster`) and keep
    // `chains[0].msa_neff == batch_leaderboard_meta.msa_neff`.
    let mut q = ConstructAuditQuery::new("");
    q.batch_construct_seqs = Some(&batch);
    let rep = svc.audit_construct(&q).expect("unpinned batch audit");
    let ch0 = &rep.chains[0];
    assert_eq!(
        ch0.msa_source,
        Some(MsaSourceKind::PooledMultiCluster),
        "AutoSeededForSuite on unpinned batch must retain PooledMultiCluster"
    );
    let meta_neff = rep
        .batch_leaderboard_meta
        .as_ref()
        .and_then(|m| m.msa_neff)
        .expect("batch_leaderboard_meta.msa_neff");
    assert_eq!(
        ch0.msa_neff,
        Some(meta_neff),
        "chains[0].msa_neff must match batch_leaderboard_meta.msa_neff without split-brain"
    );
}

#[test]
fn opt_eval_parity_wt_homology_mutation_invariance_and_unit_parity() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (svc, wt_seq, _cid0) = build_two_homologous_clusters_with_vep(dir.path());

    // 1. WT-only `evaluate_construct` vs WT + `mutations=[...]` MUST emit identical
    //    `homolog_count`, `neff`, and `evidence_coverage.homology` (`INV-5`).
    let q_wt_only = ConstructAuditQuery::new(&wt_seq);
    let rep_wt = svc.audit_construct(&q_wt_only).expect("wt-only audit");
    let ch_wt = &rep_wt.chains[0];

    let wt_first = wt_seq.as_bytes()[0] as char;
    let alt_first = if wt_first == 'V' { 'A' } else { 'V' };
    let mut_specs = [format!("{wt_first}1{alt_first}")];
    let mut q_with_muts = ConstructAuditQuery::new(&wt_seq);
    q_with_muts.mutations = Some(&mut_specs);
    let rep_muts = svc
        .audit_construct(&q_with_muts)
        .expect("wt+mutations audit");
    let ch_muts = &rep_muts.chains[0];

    assert_eq!(
        ch_wt.homolog_count, ch_muts.homolog_count,
        "WT homolog_count must be invariant to whether mutations=[] are supplied"
    );
    assert_eq!(
        ch_wt.neff.map(f32::to_bits),
        ch_muts.neff.map(f32::to_bits),
        "WT neff must be bit-identical whether or not mutations=[] are supplied"
    );
    assert_eq!(
        ch_wt.evidence_coverage.homology, ch_muts.evidence_coverage.homology,
        "WT evidence_coverage.homology must be invariant to mutations=[]"
    );

    // 2. Unit homogeneity & numerical parity (`INV-2`): `evaluate_construct` batch_leaderboard
    //    and `optimize_construct` both emit `score_unit = "calibrated_nats"` and agree to <= 1e-4
    //    nats on the exact same single mutation.
    let meta = rep_muts
        .batch_leaderboard_meta
        .as_ref()
        .expect("batch_leaderboard_meta");
    assert_eq!(meta.score_unit.as_deref(), Some("calibrated_nats"));
    let row = rep_muts
        .batch_leaderboard
        .as_ref()
        .and_then(|lb| lb.iter().find(|e| e.construct_label == mut_specs[0]))
        .expect("mutation row");
    let eval_total = row.composite_score.expect("eval composite_score");
    let eval_evo = row.evo_delta_e.expect("eval evo_delta_e");

    let ctx = VepDriverContext::from_service(&svc).expect("vep ctx");
    let mut opt_req = PvvepOptimizeRequest::with_defaults(VepTargetInput::SequenceOrFasta(&wt_seq));
    let allowed = format!("1={alt_first}");
    opt_req.min_mutations = 1;
    opt_req.max_mutations = 1;
    opt_req.top_k = 1;
    opt_req.allowed_aas = Some(&allowed);
    opt_req.strategy = OptimizeStrategyKind::Beam;
    opt_req.developability_mode = DevelopabilityCheckMode::Skipped;
    let opt_rep = PvvepOptimizeService::optimize(&ctx, &opt_req).expect("opt");
    assert_eq!(opt_rep.score_unit, "calibrated_nats");
    let opt_cand = &opt_rep.candidates[0];
    assert_eq!(opt_cand.mutation_summary, mut_specs[0]);
    assert!(
        (opt_cand.total_delta_e - eval_total).abs() <= 1e-4,
        "optimize_construct total_delta_e ({}) must match evaluate_construct ({eval_total}) in calibrated_nats",
        opt_cand.total_delta_e
    );
    assert!(
        (opt_cand.evo_delta_e.expect("opt evo") - eval_evo).abs() <= 1e-4,
        "optimize_construct evo_delta_e ({:?}) must match evaluate_construct ({eval_evo}) in calibrated_nats",
        opt_cand.evo_delta_e
    );
}

#[test]
fn opt_eval_parity_kras_active_site_and_holo_cofactor_lock_ssot() {
    use pvault_3d::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms};
    use pvault_core::types::{CofactorCode, ConstructSpan1, SequenceTermini, StructureSource};
    use pvault_query::service::discovery::PrecomputedCluster3d;
    use pvault_storage::p3d::{
        EnsembleResolutionSource, ResolvedSequenceEnsemble3D, StoredEnsemble3D,
    };

    // KRAS-like 60-aa sequence containing canonical Walker A / P-loop (`GAGGVGKS` at 1-based 10..=17)
    // followed by `A18` (1-based 18, index 17) coordinating holo GDP/Mg2+ in an experimental crystal.
    let seq_str = "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAG";
    let residues: Vec<Residue> = seq_str
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let atoms0: Vec<BackboneResidueAtoms> = (0..residues.len())
        .map(|i| {
            let fi = i as f32;
            let ca = [fi * 3.8, 0.0, 0.0];
            BackboneResidueAtoms {
                n: [ca[0] - 0.8, -0.4, 0.0],
                ca,
                c: [ca[0] + 0.8, 0.4, 0.0],
                o: [ca[0] + 1.2, 0.9, 0.0],
                cb: [ca[0] + 0.4, -0.9, 0.2],
            }
        })
        .collect();
    let state0 =
        AnchoredTorsionFrame::from_cartesian_with_gaps(&residues, &atoms0, None, &[]).expect("s0");
    let resolved_3d = ResolvedSequenceEnsemble3D {
        source: EnsembleResolutionSource::InlineStructure,
        structure_source: Some(StructureSource::WwPdb),
        license: None,
        chain_residues: residues.clone(),
        ensemble: StoredEnsemble3D {
            state0,
            variant_deltas: Vec::new(),
        },
        states_3di: None,
        span: None,
        full_chain_len: Some(u16::try_from(residues.len()).expect("len u16")),
        termini: SequenceTermini::default(),
        ref_segments: Vec::new(),
        seqres_n_lead: 0,
        seqres_c_tail: 0,
        mean_plddt: None,
        mean_b_factor: Some(15.0),
        resolution_angstroms: Some(1.45),
        primary_accession: Some("4OBE_A".to_owned()),
        secondary_accession: None,
        bound_cofactors: vec![CofactorCode::from_ascii_trimmed("GDP").expect("GDP")],
        // Experimental holo GDP contacts on 0-based indices 9..=17 (1-based 10..=18, including
        // A18 outside the 1D PROSITE Walker A 10..=17 motif).
        cofactor_contact_positions: (9u16..=17u16).collect(),
        ligand_contacts: Vec::new(),
        disulfide_pairs: Vec::new(),
        interchain_disulfide_positions: Vec::new(),
    };
    let p3d = PrecomputedCluster3d::new(residues.clone(), resolved_3d, atoms0);

    let ssot_mask = crate::vep_landscape::extract_active_site_and_cofactor_lock_mask(
        &residues,
        Some(&p3d),
        None,
        true,
    );
    let locked_1based: Vec<usize> = ssot_mask
        .iter()
        .enumerate()
        .filter_map(|(i, &b)| b.then_some(i + 1))
        .collect();
    assert_eq!(
        locked_1based,
        (10..=18).collect::<Vec<_>>(),
        "SSOT active-site + experimental holo GDP contact mask must lock KRAS P-loop 10..=18"
    );

    // Same mask via `extract_functional_site_locks` (used by `optimize_construct`) must match 1:1
    // after lossless RLE expansion.
    let opt_locks =
        crate::vep_landscape::extract_functional_site_locks(&residues, Some(&p3d), None, None);
    let opt_locked_1based: Vec<usize> = opt_locks
        .locked_sites
        .iter()
        .flat_map(|e| usize::from(e.start)..=usize::from(e.end))
        .collect();
    assert_eq!(
        opt_locked_1based,
        (10..=18).collect::<Vec<_>>(),
        "optimize_construct functional_locks must match evaluate_construct DMS SSOT 10..=18"
    );
    assert!(ConstructSpan1::from_raw_1based(10, 18).is_some());
}

fn build_exp_vs_afdb_p3d_reader(
    dir: &std::path::Path,
    wt_res: &[Residue],
) -> Arc<pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>> {
    use pvault_3d::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms};
    use pvault_core::types::{CanonicalSpan0, ExperimentalResolution, StructureSource, TaxId};
    use pvault_storage::p3d::{
        LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
    };

    let len_u16 = u16::try_from(wt_res.len()).expect("len u16");
    let make_atoms = |pitch_z: f32, radius: f32| -> Vec<BackboneResidueAtoms> {
        (0..wt_res.len())
            .map(|i| {
                let fi = i as f32;
                let theta = fi * 1.1;
                let ca = [radius * theta.cos(), radius * theta.sin(), fi * pitch_z];
                BackboneResidueAtoms {
                    n: [ca[0] - 0.8, ca[1] - 0.4, ca[2] - 0.4],
                    ca,
                    c: [ca[0] + 0.8, ca[1] + 0.4, ca[2] + 0.4],
                    o: [ca[0] + 1.2, ca[1] + 0.9, ca[2] + 0.5],
                    cb: [ca[0] + 0.4, ca[1] - 0.9, ca[2] + 0.2],
                }
            })
            .collect()
    };
    let atoms_afdb = make_atoms(1.5, 2.3);
    let atoms_xray = make_atoms(3.2, 4.8);
    let p3d_path = dir.join("exp_vs_afdb.p3d");
    let mut pw = StructureVaultWriter::new();
    let frame_afdb = AnchoredTorsionFrame::from_cartesian(wt_res, &atoms_afdb, None).expect("af");
    pw.add_chain(P3dChainInput {
        accession: "AF-PURZ_WT-F1".to_owned(),
        secondary_accession: Some("PURZ_WT".to_owned()),
        description: "AFDB predicted model".to_owned(),
        tax_id: TaxId::new(9606),
        residues: wt_res.to_vec(),
        span: CanonicalSpan0::from_raw(0, len_u16).expect("span"),
        resolution: None,
        source: StructureSource::AfdbSwissProt,
        col0_quality_q: 92,
        col1_worst_quality_q: 88,
        states_3di: pvault_3d::state3di::extract_3di_sequence(&atoms_afdb),
        state0_frame: frame_afdb,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })
    .expect("add afdb");
    let frame_xray = AnchoredTorsionFrame::from_cartesian(wt_res, &atoms_xray, None).expect("xr");
    pw.add_chain(P3dChainInput {
        accession: "2VB1_A".to_owned(),
        secondary_accession: Some("PURZ_WT".to_owned()),
        description: "Experimental X-ray crystal".to_owned(),
        tax_id: TaxId::new(9606),
        residues: wt_res.to_vec(),
        span: CanonicalSpan0::from_raw(0, len_u16).expect("span"),
        resolution: ExperimentalResolution::from_angstroms(0.65),
        source: StructureSource::WwPdb,
        col0_quality_q: 15,
        col1_worst_quality_q: 20,
        states_3di: pvault_3d::state3di::extract_3di_sequence(&atoms_xray),
        state0_frame: frame_xray,
        variants: Vec::new(),
        bound_cofactors: Vec::new(),
        cofactor_contact_positions: Vec::new(),
    })
    .expect("add xray");
    pw.finish(&p3d_path).expect("finish p3d");
    Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("open p3d"))
            .expect("p3d reader"),
    )
}

#[test]
fn opt_eval_parity_experimental_pdb_preferred_over_afdb_in_vep_landscape_and_optimize() {
    use pvault_core::biophysics::ConstructCompartmentIntent;
    use pvault_core::types::StructureSource;

    let dir = tempfile::tempdir().expect("tempdir");
    let (base_svc, wt_seq, _cid0) = build_two_homologous_clusters_with_vep(dir.path());
    let wt_res: Vec<Residue> = wt_seq
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let svc = base_svc.with_structure_vault(build_exp_vs_afdb_p3d_reader(dir.path(), &wt_res));

    // Both `VepLandscapeDriver` (accession AND raw sequence) and `evaluate_construct` must pick
    // the experimental X-ray structure `2VB1_A` over `AF-PURZ_WT-F1` (`INV-3`).
    let ctx = VepDriverContext::from_service(&svc).expect("ctx");
    for target in [
        VepTargetInput::Accession("PURZ_WT/1-60"),
        VepTargetInput::SequenceOrFasta(&wt_seq),
    ] {
        let req = crate::vep_landscape::VepLandscapeRequest {
            target,
            window: None,
            top_k_stabilizing: 5,
            top_k_couplings: 5,
            intent: ConstructCompartmentIntent::Cytosolic,
            host: None,
            staged_resolver: None,
        };
        let land =
            crate::vep_landscape::VepLandscapeDriver::compute_landscape(&ctx, &req).expect("land");
        let p3d = land.resolved_p3d.as_ref().expect("resolved p3d");
        assert!(
            p3d.resolved_3d
                .structure_source
                .is_some_and(StructureSource::is_experimental),
            "VepLandscapeDriver must prefer experimental PDB 2VB1_A over AFDB, got {:?}",
            p3d.resolved_3d.primary_accession
        );
        assert_eq!(p3d.resolved_3d.primary_accession.as_deref(), Some("2VB1_A"));
    }

    let wt_first = wt_seq.as_bytes()[0] as char;
    let alt_first = if wt_first == 'V' { 'A' } else { 'V' };
    let spec = [format!("{wt_first}1{alt_first}")];
    let mut eval_q = ConstructAuditQuery::new(&wt_seq);
    eval_q.mutations = Some(&spec);
    let eval_rep = svc.audit_construct(&eval_q).expect("eval");
    let row = eval_rep
        .batch_leaderboard
        .as_ref()
        .and_then(|lb| lb.iter().find(|e| e.construct_label == spec[0]))
        .expect("mut row");

    let mut opt_req =
        PvvepOptimizeRequest::with_defaults(VepTargetInput::Accession("PURZ_WT/1-60"));
    let allowed = format!("1={alt_first}");
    opt_req.min_mutations = 1;
    opt_req.max_mutations = 1;
    opt_req.top_k = 1;
    opt_req.allowed_aas = Some(&allowed);
    opt_req.strategy = OptimizeStrategyKind::Beam;
    let opt_rep = PvvepOptimizeService::optimize(&ctx, &opt_req).expect("opt");
    assert!(
        opt_rep
            .lock_coverage_note
            .as_deref()
            .is_none_or(|n| !n.contains("predicted structure only")),
        "experimental 2VB1_A must never claim 'predicted structure only': {:?}",
        opt_rep.lock_coverage_note
    );
    let cand = &opt_rep.candidates[0];
    assert!((cand.total_delta_e - row.composite_score.expect("comp")).abs() <= 1e-4);
    assert!(
        (cand.struct3d_delta_e.expect("opt s3d") - row.struct3d_delta_e.expect("eval s3d")).abs()
            <= 1e-4
    );
}

fn build_kras_holo_p3d_reader(
    dir: &std::path::Path,
    wt_res: &[Residue],
) -> Arc<pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>> {
    use pvault_3d::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms};
    use pvault_core::types::{
        CanonicalSpan0, CofactorCode, ExperimentalResolution, RawLigandChemistryDesc,
        StructureSource, TaxId,
    };
    use pvault_storage::p3d::{
        LocalP3dMmapStorage, P3dChainInput, StructureVaultReader, StructureVaultWriter,
        format::P3dLigandContactInput,
    };

    let len_u16 = u16::try_from(wt_res.len()).expect("len u16");
    let atoms: Vec<BackboneResidueAtoms> = (0..wt_res.len())
        .map(|i| {
            let fi = i as f32;
            let theta = fi * 0.9;
            let ca = [5.0 * theta.cos(), 5.0 * theta.sin(), fi * 2.2];
            BackboneResidueAtoms {
                n: [ca[0] - 0.8, ca[1] - 0.4, ca[2] - 0.4],
                ca,
                c: [ca[0] + 0.8, ca[1] + 0.4, ca[2] + 0.4],
                o: [ca[0] + 1.2, ca[1] + 0.9, ca[2] + 0.5],
                cb: [ca[0] + 0.4, ca[1] - 0.9, ca[2] + 0.2],
            }
        })
        .collect();
    let frame = AnchoredTorsionFrame::from_cartesian(wt_res, &atoms, None).expect("frame");
    let states_3di = pvault_3d::state3di::extract_3di_sequence(&atoms);
    let gdp = CofactorCode::from_ascii_trimmed("GDP").expect("GDP");
    let mg = CofactorCode::from_ascii_trimmed("MG").expect("MG");
    let pocket: Vec<u16> = (9u16..=17u16).collect();

    let p3d_path = dir.join("kras_apo_holo.p3d");
    let mut pw = StructureVaultWriter::new();
    for (acc, res_a, is_holo) in [
        ("9APO_A", 1.10, false),
        ("8T71_A", 1.90, true),
        ("8T72_A", 1.90, true),
    ] {
        let chain_input = P3dChainInput {
            accession: acc.to_owned(),
            secondary_accession: Some("P01116".to_owned()),
            description: if is_holo {
                "Holo GDP+MG KRAS"
            } else {
                "High-res apo KRAS"
            }
            .to_owned(),
            tax_id: TaxId::new(9606),
            residues: wt_res.to_vec(),
            span: CanonicalSpan0::from_raw(0, len_u16).expect("span"),
            resolution: ExperimentalResolution::from_angstroms(res_a),
            source: StructureSource::WwPdb,
            col0_quality_q: 20,
            col1_worst_quality_q: 25,
            states_3di: states_3di.clone(),
            state0_frame: frame.clone(),
            variants: Vec::new(),
            bound_cofactors: if is_holo { vec![gdp, mg] } else { Vec::new() },
            cofactor_contact_positions: if is_holo { pocket.clone() } else { Vec::new() },
        };
        if is_holo {
            let entries = vec![
                P3dLigandContactInput {
                    code: gdp,
                    chemistry: RawLigandChemistryDesc {
                        donor_atom_count: 6,
                        cys_donors: 0,
                        his_asp_glu_donors: 1,
                        min_dist_tenth_a: 26,
                        flags: 0,
                        reserved: 0,
                    },
                    contact_positions: pocket.clone(),
                    direct_metal_contact_positions: Vec::new(),
                },
                P3dLigandContactInput {
                    code: mg,
                    chemistry: RawLigandChemistryDesc {
                        donor_atom_count: 4,
                        cys_donors: 0,
                        his_asp_glu_donors: 2,
                        min_dist_tenth_a: 21,
                        flags: 0,
                        reserved: 0,
                    },
                    contact_positions: vec![16, 17],
                    direct_metal_contact_positions: vec![16, 17],
                },
            ];
            pw.add_chain_with_ligand_contacts(chain_input, entries)
                .expect("add holo chain");
        } else {
            pw.add_chain(chain_input).expect("add chain");
        }
    }
    pw.finish(&p3d_path).expect("finish p3d");
    Arc::new(
        StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("open p3d"))
            .expect("reader"),
    )
}

fn build_kras_apo_plus_holo_sibling_vault(
    dir: &std::path::Path,
    wt_seq: &str,
) -> VaultService<LocalMmapStorage> {
    let wt_res: Vec<Residue> = wt_seq
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("res"))
        .collect();
    let p3d_reader = build_kras_holo_p3d_reader(dir, &wt_res);

    let sto = format!("# STOCKHOLM 1.0\n#=GF ID KRAS_FAM\nP01116 {wt_seq}\n//\n");
    let vault_path = dir.join("kras_syn.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    pvault_test_utils::parse_stockholm_stream(std::io::Cursor::new(sto.as_bytes()), |c| {
        writer.add_cluster(c)
    })
    .expect("parse stockholm");
    writer.finish(&vault_path).expect("finish vault");
    let reader = Arc::new(
        VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open")).expect("reader"),
    );
    let model_buf = build_synthetic_pvvep08_buf(SyntheticPvvep08Spec {
        s3d_hidden_dim: 16,
        evo_hidden_dim: 16,
        s3d_num_layers: 1,
        evo_num_layers: 1,
        evo_hopfield_rank: 2,
        ..SyntheticPvvep08Spec::default()
    });
    let model_path = dir.join("kras_syn.pvvep");
    std::fs::write(&model_path, model_buf.as_bytes()).expect("write model");
    let vep_model = Arc::new(MappedPvvepModel::open(&model_path).expect("open vep"));
    VaultService::new(reader)
        .with_vep_model(vep_model)
        .with_structure_vault(p3d_reader)
}

#[test]
fn w2b_optimize_construct_cluster_holo_lock_ssot_parity_on_apo_primary_pdb() {
    // KRAS-like sequence with Walker A P-loop at 10..=17 (`GAGGVGKS`) and Mg2+/GDP contact at 18 (`A`).
    let wt_seq = "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYMRTGEGFLCVFAINNTKSFEDIHQYREQIKRVKDSDDVPMVLVGNKCDLAARTVESRQAQDLARSYGIPYIETSAKTRQGVEDAFYTLVREIRQHKLRKLNPPDESGPGCMSCKCVLS";
    let dir = tempfile::tempdir().expect("tempdir");
    let svc = build_kras_apo_plus_holo_sibling_vault(dir.path(), wt_seq);

    // 1. `evaluate_construct` windowed DMS over 10..=18 locks all 9 residues (including A18).
    let mut eval_q = ConstructAuditQuery::new(wt_seq);
    eval_q.dms_span = pvault_core::types::ConstructSpan1::from_raw_1based(10, 18);
    let eval_rep = svc.audit_construct(&eval_q).expect("eval");
    let dms = eval_rep.dms_window.expect("dms");
    assert_eq!(
        dms.locked_positions,
        (10u16..=18u16).collect::<Vec<_>>(),
        "evaluate_construct DMS must lock full holo P-loop + A18 (10..=18)"
    );

    // 2. `optimize_construct` must lock the exact same 10..=18 cofactor pocket (including A18!)
    //    and MUST NOT emit the false apo/unliganded template warning.
    let ctx = VepDriverContext::from_service(&svc).expect("ctx");
    let mut opt_req = PvvepOptimizeRequest::with_defaults(VepTargetInput::Accession("P01116"));
    opt_req.min_mutations = 1;
    opt_req.max_mutations = 1;
    opt_req.top_k = 3;
    opt_req.strategy = OptimizeStrategyKind::Beam;
    let opt_rep = PvvepOptimizeService::optimize(&ctx, &opt_req).expect("opt");
    for pos1 in 10u16..=18u16 {
        assert!(
            opt_rep.functional_locks.iter().any(|span| {
                span.contains_pos1(pos1)
                    && span
                        .reasons
                        .contains(&crate::vep_landscape::FunctionalLockReason::CofactorMetalContact)
            }),
            "optimize_construct must lock KRAS holo cofactor position {pos1} (10..=18): {:?}",
            opt_rep.functional_locks
        );
    }
    assert!(
        opt_rep
            .lock_coverage_note
            .as_deref()
            .is_none_or(|n| !n.contains("apo/unliganded")),
        "cluster-holo verified KRAS must NOT emit false apo/unliganded note: {:?}",
        opt_rep.lock_coverage_note
    );
}
