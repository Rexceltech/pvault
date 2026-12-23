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
